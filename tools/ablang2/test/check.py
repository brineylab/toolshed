"""Check all four outputs and reproduce upstream's own pseudo_log_likelihood."""
import math
import os
import pathlib
import sys

import ablang2
import numpy as np

out = pathlib.Path(sys.argv[1])
root = pathlib.Path(__file__).parent
heavy = (root / "heavy.fasta").read_text().splitlines()[1]
light = (root / "light.fasta").read_text().splitlines()[1]
masked_heavy = (root / "masked-heavy.fasta").read_text().splitlines()[1]
masked_light = (root / "masked-light.fasta").read_text().splitlines()[1]
joint_masked = (masked_heavy + masked_light).replace("<mask>", "*")
joint_truth = heavy + light
assert len(joint_masked) == len(joint_truth), "masked fixture must preserve both chain lengths"
assert all(masked == true or masked == "*"
           for masked, true in zip(joint_masked, joint_truth)), \
    "masked fixture must preserve every unmasked residue"
model = ablang2.pretrained(model_to_use=os.environ["ABLANG2_MODEL"], random_init=False,
                           ncpu=1, device="cpu")
upstream_mean = float(model([[heavy, light]], mode="pseudo_log_likelihood")[0])
expected = upstream_mean * (len(heavy) + len(light))
assert math.isfinite(upstream_mean), upstream_mean

rows = [line.rstrip("\n").split("\t") for line in (out / "pll.tsv").open()]
assert rows[0] == ["id", "pll"] and len(rows) == 2 and rows[1][0] == "brii1", rows
pll = float(rows[1][1])
assert math.isfinite(pll) and abs(pll - expected) < 0.02, (pll, expected)
print(f"pll={pll:.6f}; upstream mean={upstream_mean:.8f}, mean*residues={expected:.6f}")

emb = np.load(out / "emb.npz")
assert list(emb["ids"]) == ["brii1"]
assert emb["embeddings"].shape == (1, 480) and emb["embeddings"].dtype == np.float32
assert np.isfinite(emb["embeddings"]).all()
matrices = np.load(out / "matrix.npz")
assert list(matrices["ids"]) == ["brii1"]
assert "".join(matrices["amino_acids"].tolist()) == "ACDEFGHIKLMNPQRSTVWY"
matrix = matrices["brii1"]
assert matrix.shape == (len(heavy) + len(light), 20) and matrix.dtype == np.float32
assert np.allclose(np.exp(matrix).sum(axis=1), 1, atol=2e-5)
assert abs(matrix[np.arange(len(matrix)),
                  np.array(["ACDEFGHIKLMNPQRSTVWY".index(aa) for aa in heavy + light])].sum() - pll) < 0.001

filled = (out / "filled.fasta").read_text().splitlines()
assert filled[0] == ">brii1" and len(filled) == 2
assert len(filled[1]) == len(joint_truth) + 1 and "*" not in filled[1]
filled_sequence = filled[1].replace("|", "")
mask_positions = [i for i, residue in enumerate(joint_masked) if residue == "*"]
assert len(mask_positions) == 2
assert all(filled_sequence[i] == joint_truth[i]
           for i in range(len(joint_truth)) if i not in mask_positions)
assert all(filled_sequence[i] in "ACDEFGHIKLMNPQRSTVWY" for i in mask_positions)
assert filled[1][len(heavy)] == "|"

# Heavy-only input (empty light chain): upstream's documented convention for a
# missing chain, called here exactly the way the EPAM engine calls it
# (epam/models.py, AbLang2.probability_array_of_seq with chain="heavy":
# model([seq, ""], mode="likelihood", stepwise_masking=True), slice [1:-2],
# softmax over the 20 amino-acid columns in ACDEFGHIKLMNPQRSTVWY order).
heavy_only = np.load(out / "matrix-heavy-only.npz")
assert list(heavy_only["ids"]) == ["brii1"], heavy_only["ids"]
assert "".join(heavy_only["amino_acids"].tolist()) == "ACDEFGHIKLMNPQRSTVWY"
hm = heavy_only["brii1"]
assert hm.shape == (len(heavy), 20) and hm.dtype == np.float32, hm.shape
assert np.allclose(np.exp(hm).sum(axis=1), 1, atol=2e-5)
engine_likelihoods = model([heavy, ""], mode="likelihood", stepwise_masking=True)[0]
engine_likelihoods = np.asarray(engine_likelihoods)
assert engine_likelihoods.shape == (len(heavy) + 3, engine_likelihoods.shape[1]), \
    engine_likelihoods.shape
columns = [model.tokenizer.aa_to_token[aa] for aa in "ACDEFGHIKLMNPQRSTVWY"]
window = engine_likelihoods[1:-2][:, columns]
window = window - window.max(axis=1, keepdims=True)
engine_probs = np.exp(window)
engine_probs /= engine_probs.sum(axis=1, keepdims=True)
delta = float(np.max(np.abs(np.exp(hm) - engine_probs)))
assert delta < 2e-5, f"heavy-only matrix disagrees with the engine convention by {delta}"
rows_ho = [line.rstrip("\n").split("\t") for line in (out / "pll-heavy-only.tsv").open()]
assert rows_ho[0] == ["id", "pll"] and len(rows_ho) == 2 and rows_ho[1][0] == "brii1", rows_ho
pll_heavy_only = float(rows_ho[1][1])
heavy_columns = ["ACDEFGHIKLMNPQRSTVWY".index(aa) for aa in heavy]
assert abs(hm[np.arange(len(heavy)), np.array(heavy_columns)].sum() - pll_heavy_only) < 0.001
print(f"heavy-only matrix {hm.shape} equals the engine's empty-light convention, max |dp| {delta:.2e}; pll {pll_heavy_only:.4f}")
print("matrix", matrix.shape, matrix.dtype, "; embedding (1, 480); paired infilling preserves context")
print("ok")
