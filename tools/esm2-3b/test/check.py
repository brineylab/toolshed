"""check.py <pll.tsv> <emb.npz> <filled.fasta> <contacts.npz> <matrix.npz>: the outputs of test/run.sh have the
shapes the skill documents, from trained weights, the contact map matches the oplm reference, the matrix matches
an independent unbatched double-precision reference, and pll reproduces the published version's values."""
import math, os, sys

import numpy as np

# Ubiquitin's pll per residue: trained ESM-2 3B -0.40 and ESM-2 650M -0.58; the same family untrained about -3.5.
PLL_FLOOR = -1.5
IDS = ["peptide", "reversed", "ubiquitin"]
CONTACT_IDS = ["ubiquitin"]  # contacts.fasta, in file order
MIN_SEQ_SEP = 24             # oplm's long-range minimum sequence separation
PEARSON_FLOOR = 0.98         # the tolerance the skill states
TOP_L_FLOOR = 0.8            # the family's measured floors sit well above it
RESIDUES = "ACDEFGHIKLMNPQRSTVWY"
MATRIX_REF_TOL = 1e-3  # max |dp| per entry vs the unbatched float64 reference (measured far below; printed)
PLL_TOL = 0.05         # nats per sequence: fp32-GPU output vs the float64 reference and the published values
OFF_TOL = 0.02         # nats per residue: matrix true-residue entries sit above pll by the off-vocabulary mass

pll_tsv, emb_npz, filled, contacts_npz, matrix_npz = sys.argv[1:]

rows = [line.rstrip("\n").split("\t") for line in open(pll_tsv)]
assert rows[0] == ["id", "pll"], rows[0]
assert [r[0] for r in rows[1:]] == IDS, rows
for _, v in rows[1:]:
    assert math.isfinite(float(v)) and float(v) < 0, v
per_residue = float(rows[3][1]) / 76
assert per_residue > PLL_FLOOR, f"ubiquitin pll per residue {per_residue:.2f} is below {PLL_FLOOR}: the weights look untrained"
tool_pll = {r[0]: float(r[1]) for r in rows[1:]}

# pll reproduces the published version's values on this same fixture (the
# additive-version rule): test/pll-reference.tsv was captured once from
# esm2-3b@1.0.0's own image, same fixture, same GPU type.
ref_path = __file__.rsplit("/", 1)[0] + "/pll-reference.tsv"
ref_rows = [line.rstrip("\n").split("\t") for line in open(ref_path)]
assert ref_rows[0] == ["id", "pll"], ref_rows[0]
published = {r[0]: float(r[1]) for r in ref_rows[1:]}
assert set(published) == set(IDS), sorted(published)
for name in IDS:
    delta = abs(tool_pll[name] - published[name])
    assert delta < PLL_TOL, f"{name}: pll {tool_pll[name]:.4f} vs published {published[name]:.4f} (delta {delta:.4f})"
print("pll reproduces the published version:",
      ", ".join(f"{n} d{abs(tool_pll[n] - published[n]):.4f}" for n in IDS))

emb = np.load(emb_npz)
assert emb["embeddings"].shape == (3, 2560) and emb["embeddings"].dtype == np.float32, emb["embeddings"].shape
assert list(emb["ids"]) == IDS, emb["ids"]

seq = open(filled).read().split("\n")[1]
assert "<mask>" not in seq and len(seq) == len("MKTAYIAK.RQISF.KSH"), seq
# the context around the two masks; the model's own calls at them vary with the kernel
assert seq[:8] + seq[9:14] + seq[15:] == "MKTAYIAKRQISFKSH", seq

# The contact map against the reference computed once with oplm's compute_categorical_jacobian
# and categorical_jacobian_to_contact_map (commit 704e01f) on the same weights in bf16.
maps = np.load(contacts_npz)
reference = np.load(__file__.rsplit("/", 1)[0] + "/contacts-reference.npz")
assert list(maps.files) == CONTACT_IDS, maps.files
for name in CONTACT_IDS:
    got, ref = maps[name], reference[name].astype(np.float64)
    L = got.shape[0]
    assert got.dtype == np.float32 and got.shape == (L, L), (name, got.shape, got.dtype)
    assert np.array_equal(got, got.T), f"{name}: not exactly symmetric"
    pearson = float(np.corrcoef(got.ravel().astype(np.float64), ref.ravel())[0, 1])
    assert pearson >= PEARSON_FLOOR, f"{name}: Pearson r {pearson:.4f} < {PEARSON_FLOOR} against the oplm reference"
    i, j = np.triu_indices(L, k=MIN_SEQ_SEP)
    top = lambda a: {(int(i[k]), int(j[k])) for k in np.argsort(-a[i, j])[:L]}
    overlap = len(top(got.astype(np.float64)) & top(ref)) / L
    assert overlap >= TOP_L_FLOOR, f"{name}: top-{L} long-range overlap {overlap:.2f} < {TOP_L_FLOOR}"
    print(f"contacts {name}: L={L} pearson_r={pearson:.4f} top-{L} long-range overlap {overlap:.2f}")

# The matrix: the documented contract, then an independent unbatched
# double-precision reference -- one masked forward pass per residue with
# model.double() (on the GPU when one is visible, else the CPU), positions
# and columns derived from the tokenizer directly, sharing no code with
# the wrapper's batching loop.
import torch
from transformers import AutoTokenizer, EsmForMaskedLM

matrices = np.load(matrix_npz)
assert list(matrices["ids"]) == IDS, matrices["ids"]
assert "".join(matrices["amino_acids"].tolist()) == RESIDUES, matrices["amino_acids"]

fixture = {}
name = None
for line in open(__file__.rsplit("/", 1)[0] + "/seqs.fasta"):
    line = line.strip()
    if line.startswith(">"):
        name = line[1:]
        fixture[name] = ""
    elif line:
        fixture[name] += line

# The image ships the fp32 weights as eighty-six sha256-verified chunks of the
# two released shards; the wrapper's own loadable_model_dir assembles and
# verifies them. This check reuses it for WEIGHT LOADING ONLY: the reference
# below derives its own positions and columns from the tokenizer and runs its
# own unbatched loop, sharing nothing with the wrapper's matrix() batching.
import importlib.machinery
import importlib.util

loader = importlib.machinery.SourceFileLoader("esm2_wrapper", "/usr/local/bin/esm2")
spec = importlib.util.spec_from_file_location("esm2_wrapper", "/usr/local/bin/esm2", loader=loader)
wrapper = importlib.util.module_from_spec(spec)
loader.exec_module(wrapper)
model_dir = wrapper.loadable_model_dir()
tok = AutoTokenizer.from_pretrained(model_dir)
allowed = torch.tensor(tok.convert_tokens_to_ids(list(RESIDUES)))
assert tok.unk_token_id not in allowed.tolist(), "a standard residue maps to <unk>; the columns are wrong"
device = "cuda" if torch.cuda.is_available() else "cpu"
ref_model = EsmForMaskedLM.from_pretrained(model_dir).double().eval().to(device)
allowed = allowed.to(device)

max_dp = 0.0
max_off_per_residue = 0.0
with torch.inference_mode():
    for name in IDS:
        got = matrices[name]
        seq_i = fixture[name]
        L = len(seq_i)
        assert got.shape == (L, 20) and got.dtype == np.float32, (name, got.shape, got.dtype)
        assert np.isfinite(got).all(), f"{name}: non-finite matrix entries"
        assert np.abs(np.exp(got).sum(axis=1) - 1.0).max() < 2e-5, f"{name}: rows do not exponentiate to 1"
        ids = tok(seq_i, return_tensors="pt")["input_ids"].to(device)
        assert ids.shape[1] == L + 2, (name, ids.shape)
        ref = np.empty((L, 20), dtype=np.float64)
        ref_pll = 0.0
        for i in range(1, L + 1):
            one = ids.clone()
            one[0, i] = tok.mask_token_id
            logits = ref_model(input_ids=one).logits[0, i]
            ref[i - 1] = logits[allowed].log_softmax(-1).cpu().numpy()
            ref_pll += logits.log_softmax(-1)[ids[0, i]].item()
        dp = float(np.max(np.abs(np.exp(got.astype(np.float64)) - np.exp(ref))))
        max_dp = max(max_dp, dp)
        assert dp < MATRIX_REF_TOL, f"{name}: matrix vs unbatched float64 reference max |dp| {dp:.2e}"
        assert abs(tool_pll[name] - ref_pll) < PLL_TOL, (name, tool_pll[name], ref_pll)
        # The matrix's true-residue entries sit above pll's full-vocabulary
        # entries by exactly the off-vocabulary mass its rows renormalize away
        # (kernel noise between the two fp32 passes can push it minutely negative).
        cols = [RESIDUES.index(aa) for aa in seq_i]
        matrix_pll = float(got[np.arange(L), cols].astype(np.float64).sum())
        off_per_residue = (matrix_pll - tool_pll[name]) / L
        max_off_per_residue = max(max_off_per_residue, off_per_residue)
        assert -1e-3 <= off_per_residue < OFF_TOL, \
            f"{name}: off-vocabulary offset {off_per_residue:.4f}/residue is negative or over {OFF_TOL}"
print(f"matrix: {len(IDS)} matrices match the unbatched float64 reference, max |dp| {max_dp:.2e}; "
      f"pll matches the same reference within {PLL_TOL}; off-vocabulary mass {max_off_per_residue:.5f}/residue")
print("ok:", ", ".join(f"{r[0]} pll {r[1]}" for r in rows[1:]), f"| ubiquitin {per_residue:.2f}/residue | filled", seq)
