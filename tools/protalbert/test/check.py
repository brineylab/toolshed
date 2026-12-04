"""check.py <contacts.npz> <matrix.npz>: the outputs of test/run.sh have the shapes the skill
documents, the contact map matches the committed reference (computed with oplm's
compute_categorical_jacobian and categorical_jacobian_to_contact_map at commit
704e01f5ed4b8322bb82e0c961b2c16361c47fa2 on the same weights in bf16), and the matrix matches
an independent unbatched double-precision reference and is from trained weights."""
import hashlib
import os
import sys
import tempfile

import numpy as np

MIN_SEQ_SEP = 24  # long-range pairs, oplm's default
PEARSON = 0.98    # the skill's tolerance for GPU kernel noise
TOP_L_OVERLAP = 0.8
CONTACT_IDS = ["ubiquitin", "lysozyme"]  # seqs.fasta, in file order
LENGTHS = {"ubiquitin": 76, "lysozyme": 129}
RESIDUES = "ACDEFGHIKLMNPQRSTVWY"
IDS = ["peptide", "reversed", "ubiquitin"]  # matrix.fasta, in file order
MATRIX_REF_TOL = 1e-3  # max |dp| per entry vs the unbatched float64 reference (measured far below; printed)
LOGP_FLOOR = -3.0     # uniform over 20 residues is ln(1/20) = -3.00; at or near it is a finding, not a pass
OFF_TOL = 0.05        # nats per residue: matrix true-residue entries sit above the full-vocabulary
                       # entries by the off-vocabulary mass the 20-column rows renormalize away

# The image's own checkpoint pins, restated: the fp32 checkpoint ships as
# seven sha256-verified chunks that run.sh's commands assemble and cache
# under the system temp directory before this check runs.
CHECKPOINT_SHA256 = "5f616acbd5007236453cef55029264af6da30d8f4491a4e5f63641055e53d2b6"
CHECKPOINT_PARTS = 7
SMALL_MODEL_FILES = ("config.json", "spiece.model")


contacts_npz, matrix_npz = sys.argv[1:3]

# The contacts command against the committed reference: the additive-version
# rule, as this family has no pll to reproduce.
got, reference = np.load(contacts_npz), np.load(__file__.rsplit("/", 1)[0] + "/ref.npz")
assert list(got.files) == CONTACT_IDS == list(reference.files), (got.files, reference.files)
for name, l in LENGTHS.items():
    m, r = got[name], reference[name].astype(np.float64)
    assert m.dtype == np.float32 and m.shape == (l, l), (name, m.dtype, m.shape)
    assert np.isfinite(m).all(), f"{name}: non-finite scores"
    assert np.array_equal(m, m.T), f"{name}: the map is not exactly symmetric"
    pearson = float(np.corrcoef(m.ravel().astype(np.float64), r.ravel())[0, 1])
    assert pearson >= PEARSON, f"{name}: Pearson r {pearson:.4f} is below {PEARSON}"
    iu = np.triu_indices(l, k=MIN_SEQ_SEP)
    top = min(l, len(iu[0]))
    top_m = set(np.argsort(m[iu])[-top:].tolist())
    top_r = set(np.argsort(r[iu])[-top:].tolist())
    overlap = len(top_m & top_r) / top
    assert overlap >= TOP_L_OVERLAP, f"{name}: top-L overlap {overlap:.3f} is below {TOP_L_OVERLAP}"
    print(f"contacts {name}: L={l} pearson_r={pearson:.4f} top-{top} long-range overlap {overlap:.2f}")

# The matrix: the documented contract, then an independent unbatched
# double-precision reference -- one masked forward pass per residue with
# model.double() (on the GPU when one is visible, else the CPU), positions and
# columns derived from the tokenizer directly, sharing no code with the
# wrapper's batching loop. The reference restates the image's checkpoint pins
# and assembles the same verified file the commands cache, rather than
# importing the wrapper.
import torch
from transformers import AlbertForMaskedLM, AlbertTokenizer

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

src = os.environ["PROTALBERT_MODEL"]
cache = os.path.join(tempfile.gettempdir(), "protalbert-pytorch_model-%s.bin" % CHECKPOINT_SHA256[:16])
if not os.path.exists(cache):
    parts = [os.path.join(src, "pytorch_model.bin.part%02d" % i) for i in range(CHECKPOINT_PARTS)]
    digest = hashlib.sha256()
    fd, tmp = tempfile.mkstemp(prefix=".protalbert-check-", dir=tempfile.gettempdir())
    try:
        with os.fdopen(fd, "wb") as out:
            for part in parts:
                with open(part, "rb") as f:
                    for block in iter(lambda: f.read(8 << 20), b""):
                        digest.update(block)
                        out.write(block)
            out.flush()
        if digest.hexdigest() != CHECKPOINT_SHA256:
            sys.exit("check: the assembled checkpoint hashes to %s, not the pinned %s"
                     % (digest.hexdigest(), CHECKPOINT_SHA256))
        os.chmod(tmp, 0o644)
        os.replace(tmp, cache)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
model_dir = tempfile.mkdtemp(prefix="protalbert-check-")
for fn in SMALL_MODEL_FILES:
    os.symlink(os.path.join(src, fn), os.path.join(model_dir, fn))
os.symlink(cache, os.path.join(model_dir, "pytorch_model.bin"))

# do_lower_case=False: the repo ships no tokenizer_config.json, and
# transformers 5.x defaults AlbertTokenizer to do_lower_case=True, which
# would turn every residue into an unknown token.
tok = AlbertTokenizer.from_pretrained(model_dir, do_lower_case=False)
# The pieces carry a leading space, so the column id of a residue is its
# single-residue encoding's id, not convert_tokens_to_ids of the bare letter.
allowed = []
for aa in RESIDUES:
    encoded = tok([aa], add_special_tokens=False)["input_ids"]
    assert len(encoded) == 1 and len(encoded[0]) == 1, (aa, encoded)
    allowed.append(encoded[0][0])
assert tok.unk_token_id not in allowed, "a standard residue maps to [UNK]; the columns are wrong"
allowed = torch.tensor(allowed)
device = "cuda" if torch.cuda.is_available() else "cpu"
ref_model = AlbertForMaskedLM.from_pretrained(model_dir).double().eval().to(device)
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
        ids = tok(" ".join(seq_i), return_tensors="pt")["input_ids"].to(device)
        assert ids.shape[1] == L + 2, (name, ids.shape)
        ref = np.empty((L, 20), dtype=np.float64)
        full_pll = 0.0
        for i in range(1, L + 1):
            one = ids.clone()
            one[0, i] = tok.mask_token_id
            full = ref_model(input_ids=one).logits[0, i].log_softmax(-1)
            ref[i - 1] = full[allowed].log_softmax(-1).cpu().numpy()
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
