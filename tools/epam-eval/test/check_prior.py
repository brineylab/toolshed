"""Independent audit of `epam-eval prior` output (run with the pinned environment's python).

usage: check_prior.py PCP_CSV NUMBERING_CSV PRIOR_NPZ PARENTS_FASTA FOLD_TSV [--min-support 50] [--pseudocount 1.0] [--n-parents 12]

Recomputes the out-of-fold fit with plain loops (no numpy fitting code shared with the
tool) for a spread of parents, and compares the tool's matrix to the recomputation.
Also checks: every row exponentiates to 1, the npz follows the toolshed contract, no
parent sequence sits in two folds, and that an in-sample fit (the leak the design avoids)
would give a measurably different matrix, so the comparison could fail if the tool leaked.
"""
import argparse
import math
import sys

import numpy as np
from epam.oe_plot import get_numbering_dict
from epam.utils import load_and_filter_pcp_df
from netam.sequences import AA_STR_SORTED, translate_sequence

parser = argparse.ArgumentParser()
parser.add_argument("pcp")
parser.add_argument("numbering")
parser.add_argument("npz")
parser.add_argument("parents")
parser.add_argument("folds")
parser.add_argument("--min-support", type=int, default=50)
parser.add_argument("--pseudocount", type=float, default=1.0)
parser.add_argument("--n-parents", type=int, default=12)
args = parser.parse_args()

pcp = load_and_filter_pcp_df(args.pcp)
numbering, _ = get_numbering_dict(args.numbering, pcp, False, "imgt")
numbering.pop(("reference", 0), None)
fold_of = {}
for line in list(open(args.folds))[1:]:
    index, _sample, _family, fold = line.rstrip("\n").split("\t")
    fold_of[int(index)] = int(fold)

parent_of_row, child_of_row = {}, {}
for index in pcp.index:
    parent_of_row[index] = translate_sequence(pcp.at[index, "parent"])
    child_of_row[index] = translate_sequence(pcp.at[index, "child"])

archive = np.load(args.npz, allow_pickle=False)
assert "".join(archive["amino_acids"].tolist()) == AA_STR_SORTED, "column order"
ids = [str(v) for v in archive["ids"]]
assert set(archive.files) == set(ids) | {"ids", "amino_acids"}, "one array per id"
by_id = {}
name = None
for line in open(args.parents):
    line = line.strip()
    if line.startswith(">"):
        name = line[1:]
        by_id[name] = ""
    elif line:
        by_id[name] += line
assert ids == list(by_id), "ids and FASTA order differ"
for pid in ids:
    matrix = archive[pid].astype(np.float64)
    assert matrix.shape == (len(by_id[pid]), 20), pid
    assert np.abs(np.exp(matrix).sum(axis=1) - 1).max() < 1e-5, f"{pid} rows"

# no parent sequence in two folds
fold_of_parent = {}
for index in pcp.index:
    seq = parent_of_row[index]
    assert fold_of_parent.setdefault(seq, fold_of[index]) == fold_of[index], "parent in two folds"


def fit(exclude_fold):
    """Plain-loop fit from every row not in exclude_fold (None = every row)."""
    n, k = {}, {}
    subs = [[0.0] * 20 for _ in range(20)]
    for index in pcp.index:
        if exclude_fold is not None and fold_of[index] == exclude_fold:
            continue
        parent, child = parent_of_row[index], child_of_row[index]
        if len(parent) != len(child):
            continue
        labels = numbering.get((pcp.at[index, "sample_id"], pcp.at[index, "family"]))
        if labels is not None and len(labels) != len(parent):
            labels = None
        for i, (a, b) in enumerate(zip(parent, child)):
            if a not in AA_STR_SORTED or b not in AA_STR_SORTED:
                continue
            if a != b:
                subs[AA_STR_SORTED.index(a)][AA_STR_SORTED.index(b)] += 1
            if labels is not None:
                n[labels[i]] = n.get(labels[i], 0) + 1
                k[labels[i]] = k.get(labels[i], 0) + (a != b)
    kept = {lab: k[lab] / n[lab] for lab in n if n[lab] >= args.min_support}
    fallback = sum(k[lab] for lab in kept) / sum(n[lab] for lab in kept)
    sub = []
    for a in range(20):
        row = [0.0 if b == a else subs[a][b] + args.pseudocount for b in range(20)]
        total = sum(row)
        sub.append([v / total for v in row])
    return kept, fallback, sub


def matrix_for(seq, kept, fallback, sub):
    rows_of = [i for i in pcp.index if parent_of_row[i] == seq]
    labels = None
    for index in rows_of:
        candidate = numbering.get((pcp.at[index, "sample_id"], pcp.at[index, "family"]))
        if candidate is not None and len(candidate) == len(seq):
            labels = candidate
            break
    out = np.zeros((len(seq), 20))
    for i, residue in enumerate(seq):
        p = kept.get(labels[i], fallback) if labels is not None else fallback
        p = min(max(p, 1e-6), 1 - 1e-6)
        a = AA_STR_SORTED.index(residue)
        for b in range(20):
            out[i, b] = (1 - p) if b == a else p * sub[a][b]
    return np.log(out)


# a spread of parents, covering every fold
by_fold = {}
for pid in ids:
    by_fold.setdefault(fold_of_parent[by_id[pid]], []).append(pid)
chosen = []
while len(chosen) < args.n_parents and any(by_fold.values()):
    for fold in sorted(by_fold):
        if by_fold[fold] and len(chosen) < args.n_parents:
            chosen.append(by_fold[fold].pop(len(by_fold[fold]) // 2))
cache = {}
worst_oof = 0.0
worst_leak_gap = 0.0
for pid in chosen:
    seq = by_id[pid]
    fold = fold_of_parent[seq]
    if fold not in cache:
        cache[fold] = fit(fold)
    expected = matrix_for(seq, *cache[fold])
    delta = float(np.abs(np.exp(expected) - np.exp(archive[pid].astype(np.float64))).max())
    worst_oof = max(worst_oof, delta)
    if None not in cache:
        cache[None] = fit(None)
    leaked = matrix_for(seq, *cache[None])
    worst_leak_gap = max(
        worst_leak_gap, float(np.abs(np.exp(leaked) - np.exp(expected)).max())
    )
assert worst_oof < 1e-5, f"tool differs from the independent out-of-fold fit by {worst_oof:.2e}"
assert worst_leak_gap > 1e-4, (
    f"an in-sample fit differs from the out-of-fold one by only {worst_leak_gap:.2e}: "
    "the audit could not tell a leaking tool from a correct one"
)
print(
    f"prior audit ok: {len(ids)} parents, contract and normalization hold, no parent in two "
    f"folds, {len(chosen)} parents recomputed independently (max |dp| {worst_oof:.2e}, in-sample "
    f"fit would differ by up to {worst_leak_gap:.2e})"
)
