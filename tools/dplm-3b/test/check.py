"""check.py <contacts.npz> <matrix.npz>: the outputs of test/run.sh have the shapes the skill documents,
the contact map matches the oplm reference, and the matrix matches an independent unbatched
double-precision reference and is from trained weights.

The contacts reference was computed with oplm's compute_categorical_jacobian and
categorical_jacobian_to_contact_map (briney/oplm at 704e01f5ed4b8322bb82e0c961b2c16361c47fa2)
on the same DPLM weights in bf16. The contacts tolerances are the skill's: Pearson r >= 0.98
and top-L long-range overlap >= 0.8, allowing GPU kernel noise; symmetry is exact.
"""
import os
import sys

import numpy as np

PEARSON_FLOOR = 0.98   # the skill's tolerance for GPU kernel noise
TOP_L_OVERLAP_FLOOR = 0.8
MIN_SEQ_SEP = 24       # oplm's long-range separation
LENGTHS = {"ubiquitin": 76}  # the contacts fixture's sequence; L for top-L
RESIDUES = "ACDEFGHIKLMNPQRSTVWY"
IDS = ["peptide", "reversed", "ubiquitin"]  # matrix.fasta, in file order
MATRIX_REF_TOL = 1e-3  # max |dp| per entry vs the unbatched float64 reference (measured far below; printed)
LOGP_FLOOR = -3.0      # uniform over 20 residues is ln(1/20) = -3.00; at or near it is a finding, not a pass
OFF_TOL = 0.05         # nats per residue: matrix true-residue entries sit above the full-vocabulary
                        # entries by the off-vocabulary mass the 20-column rows renormalize away


def top_l_pairs(scores, l):
    """The top-l long-range pairs of an (L, L) map, as a set of (i, j) with i < j, ties by position."""
    n = scores.shape[0]
    iu, ju = np.triu_indices(n, k=MIN_SEQ_SEP)
    order = np.lexsort((ju, iu, -scores[iu, ju].astype(np.float64)))
    return {(int(iu[k]), int(ju[k])) for k in order[:l]}


contacts_npz, matrix_npz = sys.argv[1:3]

contacts, reference = np.load(contacts_npz), np.load(__file__.rsplit("/", 1)[0] + "/reference.npz")

assert contacts.files == list(LENGTHS) == reference.files, (contacts.files, reference.files)
for name, l in LENGTHS.items():
    got, want = contacts[name], reference[name].astype(np.float64)
    assert got.shape == (l, l), (name, got.shape)
    assert got.dtype == np.float32, (name, got.dtype)
    assert np.isfinite(got).all(), name
    assert np.array_equal(got, got.T), f"{name}: the map is not exactly symmetric"

    r = float(np.corrcoef(got.ravel(), want.ravel())[0, 1])
    assert r >= PEARSON_FLOOR, f"{name}: Pearson r {r:.4f} < {PEARSON_FLOOR}"

    overlap = len(top_l_pairs(got, l) & top_l_pairs(want, l)) / l
    assert overlap >= TOP_L_OVERLAP_FLOOR, f"{name}: top-{l} long-range overlap {overlap:.2f} < {TOP_L_OVERLAP_FLOOR}"

    print(f"contacts {name} ({l} residues): symmetric, r={r:.4f}, top-{l} overlap={overlap:.2f}")

# The matrix: the documented contract, then an independent unbatched
# double-precision reference -- one masked forward pass per residue with
# model.double() (on the GPU when one is visible, else the CPU), positions
# derived from the tokenizer's own decoded token list and columns from
# single-residue encoding, sharing no code with the wrapper's batching loop.
# The reference loads the same vendored EsmForDPLM the wrapper runs, the only
# loader this family has, but recomputes everything the matrix contract
# describes on its own; the fp32 checkpoint casts to double exactly.
sys.path.insert(0, "/opt/src")
import torch
from transformers import AutoConfig, AutoTokenizer

from dplm_modeling_esm import EsmForDPLM

matrices = np.load(matrix_npz)
assert list(matrices["ids"]) == IDS, matrices["ids"]
assert "".join(matrices["amino_acids"].tolist()) == RESIDUES, matrices["amino_acids"]

fixture = {}
name = None
for line in open(__file__.rsplit("/", 1)[0] + "/matrix.fasta"):
    line = line.strip()
    if line.startswith(">"):
        name = line[1:]
        fixture[name] = ""
    elif line:
        fixture[name] += line

model_dir = os.environ.get("DPLM_MODEL", "/opt/model")
tok = AutoTokenizer.from_pretrained(model_dir)
allowed = torch.tensor([tok.encode(aa, add_special_tokens=False)[0] for aa in RESIDUES])
for aa, i in zip(RESIDUES, allowed.tolist()):
    assert tok.decode([i]).strip() == aa, f"the column token {i!r} for {aa!r} does not decode back to it"
device = "cuda" if torch.cuda.is_available() else "cpu"
cfg = AutoConfig.from_pretrained(model_dir)
cfg._name_or_path = model_dir  # EsmForDPLM.__init__ loads its tokenizer from this path
ref_model = EsmForDPLM.from_pretrained(model_dir, config=cfg).double().eval().to(device)
allowed = allowed.to(device)

max_dp = 0.0
max_off_per_residue = 0.0
mean_logps = []
with torch.inference_mode():
    for name in IDS:
        got = matrices[name]
        seq_i = fixture[name]
        L = len(seq_i)
        assert got.shape == (L, 20) and got.dtype == np.float32, (name, got.shape, got.dtype)
        assert np.isfinite(got).all(), f"{name}: non-finite matrix entries"
        assert np.abs(np.exp(got).sum(axis=1) - 1.0).max() < 2e-5, f"{name}: rows do not exponentiate to 1"
        ids = tok(seq_i, return_tensors="pt")["input_ids"].to(device)
        tokens = tok.convert_ids_to_tokens(ids[0].tolist())
        positions = [i for i, t in enumerate(tokens) if t in RESIDUES]
        assert len(positions) == L, (name, len(positions), L)
        ref = np.empty((L, 20), dtype=np.float64)
        full_pll = 0.0
        for k, i in enumerate(positions):
            one = ids.clone()
            one[0, i] = tok.mask_token_id
            full = ref_model(input_ids=one)["logits"][0, i].log_softmax(-1)
            ref[k] = full[allowed].log_softmax(-1).cpu().numpy()
            full_pll += full[ids[0, i]].item()
        dp = float(np.max(np.abs(np.exp(got.astype(np.float64)) - np.exp(ref))))
        max_dp = max(max_dp, dp)
        assert dp < MATRIX_REF_TOL, f"{name}: matrix vs unbatched float64 reference max |dp| {dp:.2e}"
        # The matrix's true-residue entries sit above the full-vocabulary
        # entries by exactly the off-vocabulary mass its rows renormalize away
        # (fp32-vs-double noise between the two passes can push it minutely negative).
        cols = [RESIDUES.index(aa) for aa in seq_i]
        matrix_true = got[np.arange(L), cols].astype(np.float64)
        mean_logps.append(float(matrix_true.mean()))
        off_per_residue = float(matrix_true.sum() - full_pll) / L
        max_off_per_residue = max(max_off_per_residue, off_per_residue)
        assert -0.005 <= off_per_residue < OFF_TOL, \
            f"{name}: off-vocabulary offset {off_per_residue:.4f}/residue is negative or over {OFF_TOL}"

mean_logp = float(np.mean(mean_logps))
assert mean_logp > LOGP_FLOOR, \
    f"mean true-residue logp {mean_logp:.3f} is at or below ln(1/20) = {LOGP_FLOOR:.2f}: the weights look untrained"
print(f"matrix: {len(IDS)} matrices match the unbatched float64 reference, max |dp| {max_dp:.2e}; "
      f"mean true-residue logp {mean_logp:.3f} (uniform {LOGP_FLOOR:.2f}); "
      f"off-vocabulary mass {max_off_per_residue:.5f}/residue")
print("ok: contacts and matrix")
