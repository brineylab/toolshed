"""Check paired and single-chain commands against independent Transformers calls."""
import math
import os
import pathlib
import runpy
import subprocess
import sys

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

RESIDUES = "ACDEFGHIKLMNPQRSTVWY"


def read(path):
    lines = path.read_text().splitlines()
    return lines[1].strip() if len(lines) > 1 else ""


def encode(tokenizer, heavy, light):
    """Tokenize the input form directly; X marks independently masked residues."""
    heavy_text = " ".join(heavy.replace("<mask>", "X"))
    light_text = " ".join(light.replace("<mask>", "X"))
    if not heavy:
        text = f"Ḷ {light_text}"
    elif not light:
        text = f"Ḣ {heavy_text}"
    else:
        text = f"Ḣ {heavy_text} [SEP] Ḷ {light_text}"
    token_list = tokenizer.tokenize(text)
    ids = tokenizer(text, return_tensors="pt")["input_ids"].to("cuda")
    residues = heavy.replace("<mask>", "M") + light.replace("<mask>", "M")
    positions = [index + 1 for index, token in enumerate(token_list)
                 if token in RESIDUES or token == "X"]
    assert len(positions) == len(residues), (len(positions), len(residues))
    specials = 3 if not heavy or not light else 5
    assert ids.shape[1] == len(positions) + specials
    mask_positions = [position for position in positions if token_list[position - 1] == "X"]
    assert len(mask_positions) == (heavy + light).count("<mask>")
    assert tokenizer.convert_ids_to_tokens(ids[0, positions]) == [token_list[position - 1] for position in positions]
    ids[0, mask_positions] = tokenizer.mask_token_id
    return ids, torch.tensor(positions, device="cuda"), text


def matrix(model, tokenizer, ids, positions):
    rows = []
    with torch.inference_mode():
        for position in positions:
            batch = ids.clone()
            batch[0, position] = tokenizer.mask_token_id
            logits = model(input_ids=batch).logits[0, position]
            allowed = torch.tensor(tokenizer.convert_tokens_to_ids(list(RESIDUES)), device="cuda")
            rows.append(logits[allowed].log_softmax(-1).float().cpu().numpy())
    return np.stack(rows)


def marker_mean_pll(model, tokenizer, light, prefix):
    """One-forward-pass-per-position mean PLL of a light-only representation."""
    ids = tokenizer(prefix + " ".join(light), return_tensors="pt")["input_ids"].cuda()
    tokens = tokenizer.convert_ids_to_tokens(ids[0])
    positions = [i for i, token in enumerate(tokens) if token in RESIDUES]
    allowed = torch.tensor(tokenizer.convert_tokens_to_ids(list(RESIDUES)), device="cuda")
    pll = 0.0
    with torch.inference_mode():
        for position in positions:
            masked = ids.clone()
            masked[0, position] = tokenizer.mask_token_id
            logits = model(input_ids=masked).logits[0, position]
            pll += float(logits[allowed].log_softmax(-1)[allowed.tolist().index(int(ids[0, position]))])
    return pll / len(light)


def refused(arguments):
    result = subprocess.run(["antiberta2", "pll", *arguments], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert result.returncode != 0, result.stdout + result.stderr
    print("refused", " ".join(arguments), result.stderr.strip())


root = pathlib.Path(__file__).parent
out = pathlib.Path(sys.argv[1])
empty = root / "empty.fasta"
path = os.environ["ANTIBERTA2_MODEL"]
tokenizer = AutoTokenizer.from_pretrained(path)
model, loading_info = AutoModelForMaskedLM.from_pretrained(path, output_loading_info=True)
assert not loading_info["missing_keys"], loading_info["missing_keys"]
assert not loading_info["mismatched_keys"], loading_info["mismatched_keys"]
positions = model.roformer.encoder.embed_positions
assert torch.equal(positions.weight, positions.create_weight())
original_positions = positions.weight.clone()
extension = torch.nn.Embedding(258, original_positions.shape[1], _freeze=True)
with torch.no_grad():
    extension.weight.copy_(extension.create_weight())
assert torch.equal(original_positions, extension.weight[:256])
positions.weight = torch.nn.Parameter(extension.weight, requires_grad=False)
assert torch.equal(positions.weight[:256], original_positions)
print("extended_rotary_table", tuple(positions.weight.shape), "first_256_rows_unchanged", True)
model = model.eval().cuda()
print("load_keys", {key: loading_info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys")})

cases = [
    ("paired", "heavy.fasta", "light.fasta", "masked-heavy.fasta", "masked-light.fasta"),
    ("heavy-only", "heavy.fasta", "empty.fasta", "masked-heavy.fasta", "empty.fasta"),
    ("light-only", "empty.fasta", "light.fasta", "empty.fasta", "masked-light.fasta"),
]
for case, heavy_file, light_file, masked_heavy_file, masked_light_file in cases:
    heavy = read(root / heavy_file)
    light = read(root / light_file)
    masked_heavy = read(root / masked_heavy_file) if "masked" in masked_heavy_file else ""
    masked_light = read(root / masked_light_file) if "masked" in masked_light_file else ""
    assert (not heavy) == (heavy_file == "empty.fasta")
    assert (not light) == (light_file == "empty.fasta")
    assert (not masked_heavy) == (masked_heavy_file == "empty.fasta")
    assert (not masked_light) == (masked_light_file == "empty.fasta")
    ids, positions, text = encode(tokenizer, heavy, light)
    print(case, "format", text[:35], "...", text[-25:], "length", ids.shape[1])
    reference = matrix(model, tokenizer, ids, positions)
    columns = [RESIDUES.index(token) for token in tokenizer.convert_ids_to_tokens(ids[0, positions])]
    expected = float(reference[np.arange(len(columns)), columns].sum())
    rows = [line.rstrip("\n").split("\t") for line in (out / f"{case}-pll.tsv").open()]
    assert rows[0] == ["id", "pll"] and len(rows) == 2 and rows[1][0] == "brii1", rows
    pll = float(rows[1][1])
    assert math.isfinite(pll) and abs(pll - expected) < 0.002, (pll, expected)
    print(case, f"pll={pll:.6f}; independently masked RoFormer sum={expected:.6f}")

    with torch.inference_mode():
        upstream_embedding = model.roformer(input_ids=ids).last_hidden_state[0, positions].mean(0).cpu().numpy()
    embeddings = np.load(out / f"{case}-emb.npz")
    assert list(embeddings["ids"]) == ["brii1"]
    assert embeddings["embeddings"].shape == (1, 1024) and embeddings["embeddings"].dtype == np.float32
    print(case, "embedding_max_difference", np.max(np.abs(embeddings["embeddings"][0] - upstream_embedding)))
    assert np.allclose(embeddings["embeddings"][0], upstream_embedding, atol=2e-5)

    masked_ids, masked_positions, _ = encode(tokenizer, masked_heavy, masked_light)
    with torch.inference_mode():
        logits = model(input_ids=masked_ids).logits[0]
        allowed = torch.tensor(tokenizer.convert_tokens_to_ids(list(RESIDUES)), device="cuda")
        predictions = logits[:, allowed].argmax(-1).tolist()
    filled = "".join(RESIDUES[predictions[position]] if int(masked_ids[0, position]) == tokenizer.mask_token_id
                      else token for position, token in zip(masked_positions.tolist(),
                                                            list(masked_heavy.replace("<mask>", "M") +
                                                                 masked_light.replace("<mask>", "M"))))
    expected_sequence = filled[:len(heavy)] + "|" + filled[len(heavy):] if heavy and light else filled
    expected_fasta = [">brii1", expected_sequence]
    assert (out / f"{case}-filled.fasta").read_text().splitlines() == expected_fasta
    print(case, "fill exactly matches an independent RoFormer infill", expected_fasta[1])

    saved = np.load(out / f"{case}-matrix.npz")
    assert list(saved["ids"]) == ["brii1"]
    assert "".join(saved["amino_acids"]) == RESIDUES
    actual = saved["brii1"]
    assert actual.shape == (len(heavy) + len(light), 20) and actual.dtype == np.float32
    assert np.allclose(np.exp(actual).sum(1), 1, atol=2e-5)
    assert np.allclose(actual, reference, atol=2e-4), float(np.max(np.abs(actual - reference)))
    assert abs(actual[np.arange(len(columns)), columns].sum() - pll) < 0.001
    print(case, "matrix", actual.shape, actual.dtype, "matches independent per-position RoFormer reference")

# Verify empty FASTA records are read as missing chains, not as empty lines.
wrapper = runpy.run_path("/usr/local/bin/antiberta2")
assert wrapper["read_fasta"](str(empty), allow_empty=True) == [["brii1", ""]]

# The card's widget is `Ḣ Q V Q [MASK] E`: assert the token form itself.
card_heavy = out / "card-heavy.fasta"
card_heavy.write_text(">brii1\nQVQME\n")
card_matrix = out / "card-heavy-matrix.npz"
subprocess.run(["antiberta2", "matrix", "--heavy", str(card_heavy), "--light", str(empty),
                "--out", str(card_matrix)], check=True)
card_ids = tokenizer("Ḣ Q V Q M E", return_tensors="pt")["input_ids"]
assert card_ids[0].tolist() == [1, tokenizer.convert_tokens_to_ids("Ḣ"),
                               *[tokenizer.convert_tokens_to_ids(aa) for aa in "QVQME"], 2]
wrapper = runpy.run_path("/usr/local/bin/antiberta2")
actual_ids, _, _ = wrapper["encode"](tokenizer, ("card", "QVQ[MASK]E", ""), "cuda")
assert actual_ids[0].tolist() == [1, 26, *card_ids[0, 2:5].tolist(), 3,
                                  tokenizer.convert_tokens_to_ids("E"), 2]
assert actual_ids.shape[1] == 8  # No light marker, second [SEP], or empty light slot.
print("card-heavy token ids", actual_ids[0].tolist(), "[CLS] Ḣ Q V Q [MASK] E [SEP]")
assert np.load(card_matrix)["brii1"].shape == (5, 20)

# Every light-marker variant is measured, but the documented Ḷ encoding is fixed.
light = read(root / "light.fasta")
marker_probe = {form: marker_mean_pll(model, tokenizer, light, prefix)
                for form, prefix in (("light", "Ḷ "), ("heavy", "Ḣ "), ("none", ""))}
print("light-only mean PLL probe", " ".join(f"{form}={score:.4f}" for form, score in marker_probe.items()))

mismatch = out / "mismatch.fasta"
mismatch.write_text(">other\nACDE\n")
refused(["--heavy", str(root / "heavy.fasta"), "--light", str(mismatch), "--out", str(out / "bad.tsv")])
refused(["--heavy", str(empty), "--light", str(empty), "--out", str(out / "bad.tsv")])
# A 253-residue pair has 258 tokens: it extends the (non-learned) rotary table.
long_heavy = read(out / "long-heavy.fasta")
long_light = read(out / "long-light.fasta")
assert len(long_heavy) + len(long_light) == 253
long_ids, long_positions, _ = encode(tokenizer, long_heavy, long_light)
assert long_ids.shape[1] == 258
long_reference = matrix(model, tokenizer, long_ids, long_positions)
with np.load(out / "long-matrix.out") as saved:
    actual = saved["long"]
assert actual.shape == (253, 20) and actual.dtype == np.float32
assert np.allclose(actual, long_reference, atol=2e-4), float(np.max(np.abs(actual - long_reference)))
columns = [RESIDUES.index(token) for token in tokenizer.convert_ids_to_tokens(long_ids[0, long_positions])]
expected_pll = float(long_reference[np.arange(len(columns)), columns].sum())
pll_lines = (out / "long-pll.out").read_text().splitlines()
assert pll_lines[0] == "id\tpll"
assert abs(float(pll_lines[1].split("\t")[1]) - expected_pll) < 0.002
with torch.inference_mode():
    expected_embedding = model.roformer(input_ids=long_ids).last_hidden_state[0, long_positions].mean(0).cpu().numpy()
with np.load(out / "long-embed.out") as saved:
    assert np.allclose(saved["embeddings"][0], expected_embedding, atol=2e-5)
with torch.inference_mode():
    expected_fill = model(input_ids=long_ids).logits[0, long_positions, allowed].argmax(-1)
assert (out / "long-fill.out").read_text().splitlines() == [
    ">long", long_heavy + "|" + "".join(RESIDUES[index] for index in expected_fill.tolist())]
print("253-residue pair: all four commands match independent 258-token RoFormer calls")

print("ok")
