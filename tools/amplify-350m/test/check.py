"""check.py <pll.tsv> <emb.npz> <filled.fasta> <matrix.npz>: the outputs of test/run.sh have the
shapes the skill documents, the weights are the pinned ones, the model is trained, the matrix matches
an independent unbatched double-precision reference, and pll agrees with it."""
import hashlib, json, math, os, sys

import numpy as np

# The uniform floor: ln(1/20) = -3.00 nats per residue. A trained protein LM
# sits well above it on a natural chain; an untrained or mis-loaded one sits
# at or below. (ESM-2 8M measures -2.3 and ESM-2 650M -0.58 on the same
# ubiquitin; the same models untrained, -3.6 and -3.5.)
PLL_FLOOR = -3.0
IDS = ["peptide", "reversed", "ubiquitin"]
RESIDUES = "ACDEFGHIKLMNPQRSTVWY"
HIDDEN = 960
MATRIX_REF_TOL = 1e-3  # max |dp| per entry vs the unbatched float64 reference (measured far below; printed)
PLL_TOL = 0.05         # nats per sequence: fp32-GPU output vs the float64 reference
OFF_TOL = 0.02         # nats per residue: matrix true-residue entries sit above pll by the off-vocabulary mass

pll_tsv, emb_npz, filled, matrix_npz = sys.argv[1:]

# The weights the image carries are the pinned ones (fetch-weights verified the
# same sha256 at build; this pins the artifact the outputs below came from).
expected = open(__file__.rsplit("/", 1)[0] + "/weights.sha256").read().strip()
h = hashlib.sha256()
with open(os.path.join(os.environ["AMPLIFY_MODEL"], "model.safetensors"), "rb") as handle:
    for chunk in iter(lambda: handle.read(8 << 20), b""):
        h.update(chunk)
assert h.hexdigest() == expected, f"weights sha256 {h.hexdigest()}, pinned {expected}"

rows = [line.rstrip("\n").split("\t") for line in open(pll_tsv)]
assert rows[0] == ["id", "pll"], rows[0]
assert [r[0] for r in rows[1:]] == IDS, rows
for _, v in rows[1:]:
    assert math.isfinite(float(v)) and float(v) < 0, v
per_residue = float(rows[3][1]) / 76
assert per_residue > PLL_FLOOR, f"ubiquitin pll per residue {per_residue:.2f} is below {PLL_FLOOR}: the weights look untrained or mis-loaded"
tool_pll = {r[0]: float(r[1]) for r in rows[1:]}

emb = np.load(emb_npz)
assert emb["embeddings"].shape == (3, HIDDEN) and emb["embeddings"].dtype == np.float32, emb["embeddings"].shape
assert list(emb["ids"]) == IDS, emb["ids"]
assert np.isfinite(emb["embeddings"]).all(), "non-finite embeddings"

seq = open(filled).read().split("\n")[1]
assert "<mask>" not in seq and len(seq) == len("MKTAYIAK.RQISF.KSH"), seq
# the context around the two masks; the model's own calls at them vary with the kernel
assert seq[:8] + seq[9:14] + seq[15:] == "MKTAYIAKRQISFKSH", seq

# The matrix: the documented contract, then an independent unbatched
# double-precision reference -- one masked forward pass per residue with
# model.double() (on the GPU when one is visible, else the CPU), positions
# and columns derived from the vocabulary file directly, sharing no code
# with the wrapper's batching loop.
import torch
import safetensors.torch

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

model_dir = os.environ["AMPLIFY_MODEL"]
tokens = [line.strip() for line in open(os.path.join(model_dir, "amplify_vocab.txt"))]
assert len(tokens) == 27 and len(set(tokens)) == 27, "the vocabulary file is not AMPLIFY's 27 tokens"
aa_ids = [tokens.index(aa) for aa in RESIDUES]  # the reference's own column derivation
mask_id, bos_id, eos_id = tokens.index("<mask>"), tokens.index("<bos>"), tokens.index("<eos>")

sys.path.insert(0, model_dir)
from amplify.amplify import AMPLIFY, AMPLIFYConfig  # noqa: E402

CONFIG_KEYS = (
    "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size",
    "dropout_prob", "embedding_init_range", "decoder_init_range", "rms_norm", "norm_eps",
    "hidden_act", "layer_norm_after_embedding", "layer_norm_before_last_layer", "vocab_size",
    "ffn_bias", "att_bias", "pad_token_id", "max_length",
)
with open(os.path.join(model_dir, "config.json")) as f:
    cfg = json.load(f)
ref_model = AMPLIFY(AMPLIFYConfig(**{k: v for k, v in cfg.items() if k in CONFIG_KEYS}))
ref_model.load_state_dict(
    safetensors.torch.load_file(os.path.join(model_dir, "model.safetensors")), strict=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
ref_model = ref_model.double().eval().to(device)
allowed = torch.tensor(aa_ids, device=device)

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
        ids = [bos_id] + [tokens.index(c) for c in seq_i] + [eos_id]
        ref = np.empty((L, 20), dtype=np.float64)
        ref_pll = 0.0
        for i in range(L):
            one = list(ids)
            one[i + 1] = mask_id
            logits = ref_model(input_ids=torch.tensor([one], device=device)).logits[0, i + 1]
            ref[i] = logits[allowed].log_softmax(-1).cpu().numpy()
            ref_pll += logits.log_softmax(-1)[ids[i + 1]].item()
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
