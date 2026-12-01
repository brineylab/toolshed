"""Check all four outputs and single-chain results against upstream's own calls."""
import math
import os
import pathlib
import sys

import ablang2
import numpy as np

RESIDUES = "ACDEFGHIKLMNPQRSTVWY"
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


def read_pll(filename):
    rows = [line.rstrip("\n").split("\t") for line in (out / filename).open()]
    assert rows[0] == ["id", "pll"] and len(rows) == 2 and rows[1][0] == "brii1", rows
    value = float(rows[1][1])
    assert math.isfinite(value), value
    return value


def upstream_pll(chains):
    # pretrained's pseudo_log_likelihood returns its mean over the present
    # residue positions; the tool returns the corresponding sum.
    mean = float(model([list(chains)], mode="pseudo_log_likelihood")[0])
    assert math.isfinite(mean), mean
    return mean, mean * sum(len(chain) for chain in chains)


pll = read_pll("pll.tsv")
upstream_mean, expected = upstream_pll((heavy, light))
assert abs(pll - expected) < 0.02, (pll, expected)
print(f"pll={pll:.6f}; upstream mean={upstream_mean:.8f}, mean*residues={expected:.6f}")

emb = np.load(out / "emb.npz")
embedding = emb["embeddings"]
assert list(emb["ids"]) == ["brii1"]
assert embedding.shape == (1, 480) and embedding.dtype == np.float32
assert np.isfinite(embedding).all()
matrices = np.load(out / "matrix.npz")
assert list(matrices["ids"]) == ["brii1"]
assert "".join(matrices["amino_acids"].tolist()) == RESIDUES
matrix = matrices["brii1"]
assert matrix.shape == (len(heavy) + len(light), 20) and matrix.dtype == np.float32
assert np.allclose(np.exp(matrix).sum(axis=1), 1, atol=2e-5)
assert abs(matrix[np.arange(len(matrix)),
                  np.array([RESIDUES.index(aa) for aa in heavy + light])].sum() - pll) < 0.001


def upstream_residues(result, chains):
    # Upstream's outputs are aligned to "<VH>|<VL>", with an empty chain's
    # "<>" omitted. Its first chain starts after "<"; its lone light chain
    # starts after the separator and "<".
    return result[1:1 + len(chains[0])] if chains[0] else result[2:2 + len(chains[1])]


def check_embedding(filename, chains):
    result = np.load(out / filename)
    assert list(result["ids"]) == ["brii1"]
    actual = result["embeddings"]
    assert actual.shape == (1, 480) and actual.dtype == np.float32
    assert np.isfinite(actual).all()
    # Upstream returns residue-specific AbRep representations; the tool pools
    # their residue positions, excluding its start, end, and separator tokens.
    representations = np.asarray(model([list(chains)], mode="rescoding")[0])
    expected = upstream_residues(representations, chains).mean(axis=0)
    assert expected.shape == (480,)
    delta = float(np.max(np.abs(actual[0] - expected)))
    assert delta < 2e-5, f"{filename} disagrees with upstream by {delta}"
    print(f"{filename}: residue-pooled embeddings match upstream, max |delta| {delta:.2e}")


def check_fill(filename, heavy_input, light_input):
    lines = (out / filename).read_text().splitlines()
    assert lines[0] == ">brii1" and len(lines) == 2, lines
    result = lines[1].split("|")
    assert len(result) == 2, lines
    masked_pair = [heavy_input.replace("<mask>", "*"), light_input.replace("<mask>", "*")]
    logits = np.asarray(model([masked_pair], mode="likelihood")[0])
    columns = [model.tokenizer.aa_to_token[aa] for aa in RESIDUES]
    for chain_index, (predicted, masked) in enumerate(zip(result, masked_pair)):
        assert len(predicted) == len(masked)
        assert all(aa in RESIDUES for aa in predicted)
        assert all(actual == original or original == "*"
                   for actual, original in zip(predicted, masked))
        if masked:
            chain_logits = logits
            if chain_index == 1 and masked_pair[0]:
                # A paired light sequence follows separator, "<", and the
                # heavy chain, ending just before its final ">".
                start = len(masked_pair[0]) + 3
                chain_logits = logits[start:-1]
            positions = [i for i, residue in enumerate(masked) if residue == "*"]
            reference_logits = upstream_residues(chain_logits, masked_pair)
            reference_indices = reference_logits[positions][:, columns].argmax(-1)
            reference = "".join(RESIDUES[i] for i in reference_indices)
            assert "".join(predicted[i] for i in positions) == reference
    print(f"{filename}: infilled residues and chain layout match upstream")


check_fill("filled.fasta", masked_heavy, masked_light)


def check_single_chain(chain_name, present, pair, expected_pll,
                       paired_matrix, start, end):
    matrices = np.load(out / f"matrix-{chain_name}-only.npz")
    assert list(matrices["ids"]) == ["brii1"], matrices["ids"]
    assert "".join(matrices["amino_acids"].tolist()) == RESIDUES
    actual = matrices["brii1"]
    assert actual.shape == (len(present), 20) and actual.dtype == np.float32, actual.shape
    assert np.allclose(np.exp(actual).sum(axis=1), 1, atol=2e-5)

    # Independent application of upstream's own likelihood routine. Select
    # the formatted sequence's residue logits, dropping start/end/separators.
    logits = np.asarray(model(pair, mode="likelihood", stepwise_masking=True)[0])
    expected_shape = (len(present) + 3, logits.shape[1])
    assert logits.shape == expected_shape, (logits.shape, expected_shape)
    columns = [model.tokenizer.aa_to_token[aa] for aa in RESIDUES]
    window = logits[1:-2] if pair[0] else logits[2:-1]
    window = window[:, columns].astype(np.float64)
    window -= window.max(axis=1, keepdims=True)
    upstream_probs = np.exp(window)
    upstream_probs /= upstream_probs.sum(axis=1, keepdims=True)
    delta = float(np.max(np.abs(np.exp(actual).astype(np.float64) - upstream_probs)))
    assert delta < 2e-5, f"{chain_name}-only matrix disagrees with upstream by {delta}"

    # Copied paired rows would pass shape/normalization tests despite the
    # model having been given the absent chain's residues as well.
    paired_rows = paired_matrix[start:end].astype(np.float64)
    difference = float(np.max(np.abs(np.exp(actual).astype(np.float64) - np.exp(paired_rows))))
    assert difference > 0.001, (chain_name, difference)

    pll = read_pll(pll_filename)
    assert abs(pll - expected_pll) < 0.02, (chain_name, pll, expected_pll)
    residue_columns = np.array([RESIDUES.index(aa) for aa in present])
    assert abs(actual[np.arange(len(present)), residue_columns].sum() - pll) < 0.001
    print(f"{chain_name}-only matrix {actual.shape} matches upstream, max |dp| {delta:.2e}; "
          f"differs from paired-chain rows by {difference:.3f}; pll={pll:.6f}, "
          f"upstream mean*residues={expected_pll:.6f}")


check_embedding("emb-heavy-only.npz", (heavy, ""))
_, expected_heavy_pll = upstream_pll((heavy, ""))
check_single_chain("heavy", heavy, [heavy, ""], "pll-heavy-only.tsv",
                   expected_heavy_pll, matrix, 0, len(heavy))
check_fill("filled-heavy-only.fasta", masked_heavy, "")
check_embedding("emb-light-only.npz", ("", light))
_, expected_light_pll = upstream_pll(("", light))
check_single_chain("light", light, ["", light], "pll-light-only.tsv",
                   expected_light_pll, matrix, len(heavy), len(matrix))
check_fill("filled-light-only.fasta", "", masked_light)
print("matrix", matrix.shape, matrix.dtype, "; paired infilling preserves context; "
      "both empty-chain directions pass in pll, embed, fill, and matrix")
print("ok")
