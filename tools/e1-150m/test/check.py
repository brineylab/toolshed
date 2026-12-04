"""check.py <contacts.npz> <matrix.npz>: the contacts command's maps match the committed reference,
and the matrix command's matrices match an independent unbatched fp32 reference.

The contacts reference (reference.npz) was computed in a campaign run with
oplm's own compute_categorical_jacobian and categorical_jacobian_to_contact_map
(briney/oplm at commit 704e01f5ed4b8322bb82e0c961b2c16361c47fa2) on the same
weights in bf16; weights.sha256 pins the safetensors the image must carry.
Passes iff every map is exactly symmetric, Pearson r >= 0.98 against the
reference, and the top-L long-range (|i - j| >= 24, oplm's definition) pairs
overlap the reference's by >= 0.8.

The matrix check recomputes every fixture row one masked forward pass at a
time in fp32 -- E1's flex attention carries no fp64 kernels (the Triton CUDA
path refuses a float64 loop-carried accumulator; CPU inductor refuses fp64
FlexAttention), so the reference runs in the matrix command's own fp32 and
the tolerance is 1e-3 in probability space, measured far below. It shares no
code with the wrapper's batching loop.
"""
import hashlib
import importlib.machinery
import os
import sys
import types

import numpy as np

MIN_SEQ_SEP = 24  # oplm's long-range definition (build_structure_pair_score_data)
PEARSON_FLOOR = 0.98
TOPL_OVERLAP_FLOOR = 0.8
RESIDUES = "ACDEFGHIKLMNPQRSTVWY"  # the matrix contract's column order
MATRIX_REF_TOL = 1e-3  # max |dp| per entry vs the unbatched fp32 reference (measured far below; printed)
TRUE_LOGP_FLOOR = -1.5  # fixture-wide mean true-residue logp (the gate's basis); trained E1-150m measures about -0.04/residue on ubiquitin, about -1.70 on lysozyme, about -0.87 over this fixture, untrained about -3.0

contacts_npz, matrix_npz = sys.argv[1:]

expected = open("weights.sha256").read().strip()
h = hashlib.sha256()
with open(os.path.join(os.environ["E1_MODEL"], "model.safetensors"), "rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""):
        h.update(chunk)
assert h.hexdigest() == expected, "weights sha256 mismatch: the image is not the pinned revision"


def top_l_pairs(scores, min_sep=MIN_SEQ_SEP):
    """The top-L scoring long-range pairs, as oplm's precision@L ranks them."""
    n = scores.shape[0]
    i, j = np.triu_indices(n, k=min_sep)
    vals = scores[i, j]
    k = min(n, vals.size)
    top = np.argpartition(vals, -k)[-k:]
    return {(int(i[t]), int(j[t])) for t in top}, k


ref = np.load("reference.npz")
got = np.load(contacts_npz)
assert sorted(got.files) == sorted(ref.files), (sorted(got.files), sorted(ref.files))

for name in sorted(ref.files):
    m, r = got[name], ref[name].astype(np.float64)
    L = r.shape[0]
    assert m.shape == (L, L), (name, m.shape)
    assert m.dtype == np.float32, (name, m.dtype)
    assert np.array_equal(m, m.T), f"{name}: the map is not exactly symmetric"
    pearson = float(np.corrcoef(m.astype(np.float64).ravel(), r.ravel())[0, 1])
    assert pearson >= PEARSON_FLOOR, f"{name}: Pearson r {pearson:.4f} < {PEARSON_FLOOR}"
    mine, k = top_l_pairs(m.astype(np.float64))
    theirs, _ = top_l_pairs(r)
    overlap = len(mine & theirs) / k
    assert overlap >= TOPL_OVERLAP_FLOOR, f"{name}: top-L long-range overlap {overlap:.3f} < {TOPL_OVERLAP_FLOOR}"
    print(f"{name}: L={L} Pearson r {pearson:.4f}, top-L long-range overlap {overlap:.3f}")

# --- the matrix command ------------------------------------------------------
import torch

matrices = np.load(matrix_npz)
fixture = {}
name = None
for line in open("seqs.fasta"):
    line = line.strip()
    if line.startswith(">"):
        name = line[1:]
        fixture[name] = ""
    elif line:
        fixture[name] += line
assert sorted(matrices["ids"].tolist()) == sorted(fixture), (matrices["ids"], sorted(fixture))
assert "".join(matrices["amino_acids"].tolist()) == RESIDUES, matrices["amino_acids"]

# transformers first (its import-time find_spec("kernels") probe), then the
# spec-carrying stub whose get_kernel raises, exactly as the wrapper pins it:
# E1 takes PyTorch's own rms_norm path, the path the committed reference maps
# were computed on.
import transformers  # noqa: F401, E402

_kernels_stub = types.ModuleType("kernels")
_kernels_stub.__spec__ = importlib.machinery.ModuleSpec("kernels", None)


def _stub_get_kernel(*_args, **_kwargs):
    raise ImportError("the hub-fetched triton layer-norm is deliberately unavailable")


_kernels_stub.get_kernel = _stub_get_kernel
sys.modules["kernels"] = _kernels_stub
from E1.batch_preparer import E1BatchPreparer  # noqa: E402
from E1.modeling import E1ForMaskedLM  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
bp = E1BatchPreparer(device=device)
vocab = bp.tokenizer.get_vocab()
allowed = torch.tensor([vocab[aa] for aa in RESIDUES], device=device)
assert len(set(allowed.tolist())) == 20, "the 20 standard residues do not map to 20 distinct tokens"
ref_model = E1ForMaskedLM.from_pretrained(os.environ["E1_MODEL"], torch_dtype=torch.float32)
ref_model = ref_model.eval().to(device)

max_dp = 0.0
mean_true_logps = []
with torch.inference_mode():
    for name in matrices["ids"].tolist():
        got = matrices[name]
        seq = fixture[name]
        L = len(seq)
        assert got.shape == (L, 20) and got.dtype == np.float32, (name, got.shape, got.dtype)
        assert np.isfinite(got).all(), f"{name}: non-finite matrix entries"
        assert np.abs(np.exp(got.astype(np.float64)).sum(axis=1) - 1.0).max() < 2e-5, \
            f"{name}: rows do not exponentiate to 1"
        ref = np.empty((L, 20), dtype=np.float64)
        for i in range(L):
            batch = bp.get_batch_kwargs([seq[:i] + bp.mask_token + seq[i + 1:]], device=device)
            out = ref_model(
                input_ids=batch["input_ids"],
                within_seq_position_ids=batch["within_seq_position_ids"],
                global_position_ids=batch["global_position_ids"],
                sequence_ids=batch["sequence_ids"],
                past_key_values=None,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=False,
            )
            sel = out.logits[0, i + 2, allowed]
            ref[i] = sel.float().log_softmax(-1).cpu().numpy()
        dp = float(np.max(np.abs(np.exp(got.astype(np.float64)) - np.exp(ref))))
        max_dp = max(max_dp, dp)
        assert dp < MATRIX_REF_TOL, f"{name}: matrix vs unbatched fp32 reference max |dp| {dp:.2e}"
        cols = [RESIDUES.index(aa) for aa in seq]
        mean_true_logps.append(float(np.mean(got[np.arange(L), cols])))
        print(f"matrix {name}: L={L} max |dp| {dp:.2e}, mean true-residue logp {mean_true_logps[-1]:.3f}")

mean_true = float(np.mean(mean_true_logps))
assert mean_true > TRUE_LOGP_FLOOR, \
    f"mean true-residue logp {mean_true:.2f} is below {TRUE_LOGP_FLOOR}: the weights look untrained"
print(f"matrix: {len(matrices['ids'])} matrices match the unbatched fp32 reference, "
      f"max |dp| {max_dp:.2e}; mean true-residue logp {mean_true:.3f} (uniform -3.00)")
print("ok: contacts match the oplm reference; matrices match the unbatched fp32 reference")

