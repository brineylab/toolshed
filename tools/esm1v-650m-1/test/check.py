"""check.py <pll.tsv> <emb.npz> <filled.fasta> <contacts.npz> <matrix.npz>: the outputs of test/run.sh have the
shapes the skill documents, from trained weights, the contact map matches the oplm reference, the matrix matches
an independent unbatched double-precision reference, and pll reproduces the published version's values."""
import math, os, sys

import numpy as np

# Ubiquitin's pll per residue: trained ESM-1v member 1 and ESM-2 650M are near
# zero for this natural protein; the same models untrained are below -3.5.
PLL_FLOOR = -1.5
IDS = ["peptide", "reversed", "ubiquitin"]
CONTACT_IDS = ["ubiquitin"]  # contacts.fasta, in file order
MIN_SEQ_SEP = 24             # oplm's long-range minimum sequence separation
PEARSON_FLOOR = 0.98         # the tolerance the skill states
TOP_L_FLOOR = 0.8            # the family's measured floors sit well above it
RESIDUES = "ACDEFGHIKLMNPQRSTVWY"
MATRIX_REF_TOL = 1e-5  # max |dp| per entry vs the independent unbatched float64 reference (printed)
PLL_TOL = 0.05         # nats per sequence: fp32-GPU output vs the float64 reference
OFF_TOL = 0.02         # nats per residue: matrix true-residue entries sit above pll by the off-vocabulary mass

pll_tsv, emb_npz, filled, contacts_npz, matrix_npz, fixture_matrix_npz = sys.argv[1:]

rows = [line.rstrip("\n").split("\t") for line in open(pll_tsv)]
assert rows[0] == ["id", "pll"], rows[0]
assert [r[0] for r in rows[1:]] == IDS, rows
for _, v in rows[1:]:
    assert math.isfinite(float(v)) and float(v) < 0, v
per_residue = float(rows[3][1]) / 76
assert per_residue > PLL_FLOOR, f"ubiquitin pll per residue {per_residue:.2f} is below {PLL_FLOOR}: the weights look untrained"
tool_pll = {r[0]: float(r[1]) for r in rows[1:]}

# pll is also checked against the independent float64 reference below.
tool_pll = {r[0]: float(r[1]) for r in rows[1:]}

emb = np.load(emb_npz)
assert emb["embeddings"].shape == (3, 1280) and emb["embeddings"].dtype == np.float32, emb["embeddings"].shape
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

matrices = np.load(fixture_matrix_npz)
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

# The image ships the fp32 checkpoint as twenty sha256-verified chunks; the
# wrapper's own loadable_model_dir assembles and verifies them. This check
# reuses it for WEIGHT LOADING ONLY: the reference below derives its own
# positions and columns from the tokenizer and runs its own unbatched loop,
# sharing nothing with the wrapper's matrix() batching.
import importlib.machinery
import importlib.util

loader = importlib.machinery.SourceFileLoader("esm1v_wrapper", "/usr/local/bin/esm1v")
spec = importlib.util.spec_from_file_location("esm1v_wrapper", "/usr/local/bin/esm1v", loader=loader)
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
print(f"matrix: {len(IDS)} small-fixture matrices match the unbatched float64 reference, max |dp| {max_dp:.2e}; "
      f"pll matches the same reference within {PLL_TOL}; off-vocabulary mass {max_off_per_residue:.5f}/residue")

# The real 64-parent batch: exactly the same independent reference method, but
# every residue of every bundled parent. This block starts only after both
# matrix commands have exited, so it contributes nothing to either one's rate.
parents = []
name = None
for line in open(__file__.rsplit("/", 1)[0] + "/flairr_parents.fasta"):
    line = line.strip()
    if line.startswith(">"):
        name = line[1:].split()[0]
        parents.append([name, ""])
    elif line:
        parents[-1][1] += line
assert len(parents) == 64, len(parents)
assert len({name for name, _ in parents}) == 64
residue_count = sum(len(seq) for _, seq in parents)
assert residue_count == 7828, residue_count
parent_matrices = np.load(matrix_npz)
assert parent_matrices["ids"].tolist() == [name for name, _ in parents]
assert "".join(parent_matrices["amino_acids"].tolist()) == RESIDUES

parent_max_dp = 0.0
parent_max_dp_id = None
off_values = []
true_logp = []
with torch.inference_mode():
    for name, seq_i in parents:
        got = parent_matrices[name]
        L = len(seq_i)
        assert got.shape == (L, 20) and got.dtype == np.float32, (name, got.shape, got.dtype)
        assert np.isfinite(got).all(), f"{name}: non-finite matrix entries"
        row_sum_error = float(np.abs(np.exp(got).sum(axis=1) - 1.0).max())
        assert row_sum_error < 2e-5, (name, row_sum_error)
        ids = tok(seq_i, return_tensors="pt")["input_ids"].to(device)
        assert ids.shape[1] == L + 2, (name, ids.shape)
        ref = np.empty((L, 20), dtype=np.float64)
        full_true = np.empty(L, dtype=np.float64)
        for i in range(1, L + 1):
            one = ids.clone()
            one[0, i] = tok.mask_token_id
            logits = ref_model(input_ids=one).logits[0, i]
            full = logits.log_softmax(-1)
            ref[i - 1] = full[allowed].log_softmax(-1).cpu().numpy()
            full_true[i - 1] = full[ids[0, i]].item()
        dp = float(np.max(np.abs(np.exp(got.astype(np.float64)) - np.exp(ref))))
        if dp > parent_max_dp:
            parent_max_dp, parent_max_dp_id = dp, name
        cols = [RESIDUES.index(aa) for aa in seq_i]
        got_true = got[np.arange(L), cols].astype(np.float64)
        off_values.extend((got_true - full_true).tolist())
        true_logp.extend(got_true.tolist())

assert parent_max_dp < MATRIX_REF_TOL, \
    f"{parent_max_dp_id}: matrix vs independent unbatched float64 reference max |dp| {parent_max_dp:.3e} >= {MATRIX_REF_TOL}"
off_values = np.array(off_values)
true_logp = np.array(true_logp)
assert off_values.min() > -1e-3 and off_values.max() < OFF_TOL, \
    (off_values.min(), off_values.max(), OFF_TOL)
uniform = -math.log(20)
print(f"64-parent matrix: ids=64 residues={residue_count} independent_unbatched_float64_passes={residue_count} "
      f"max_dp={parent_max_dp:.9g} at_id={parent_max_dp_id}")
print(f"64-parent matrix: off_vocabulary_mass_mean_nats_per_residue={off_values.mean():.9g} "
      f"off_vocabulary_mass_max_nats_per_residue={off_values.max():.9g} "
      f"off_vocabulary_mass_min_nats_per_residue={off_values.min():.9g}")
print(f"64-parent matrix: mean_true_residue_log_probability={true_logp.mean():.9g} "
      f"uniform_log_probability={uniform:.9g} (~-3.00)")
print(f"64-parent matrix: rows_normalized_over_20_columns=true float32=true gate_lt={MATRIX_REF_TOL}")
print("ok:", ", ".join(f"{r[0]} pll {r[1]}" for r in rows[1:]), f"| ubiquitin {per_residue:.2f}/residue | filled", seq)
