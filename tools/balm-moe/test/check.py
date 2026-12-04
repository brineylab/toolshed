"""Check all four commands against independent references, in two precisions.

Then the real workload: the 64-parent FLAIRR batch through `matrix`, under
the campaign's 1e-5 gate -- the CLI's float32 npz against an unbatched fp64
reference (the CLI computes this route in float64 and stores float32: the
shed's four-layer sapiens stack measured 1.21e-05 in fp32 on this same
batch, past the gate), with the wrapper's own route rerun in fp64 on the
fixture, where any algorithmic difference survives at the 1e-5 gate -- with
the off-vocabulary mass and the mean true-residue log-probability the
sanity gate reads. Two full passes of the batch (the CLI's and this
reference) fit the test's half hour; a third would not, so the route rerun
stays on the fixture, whose route is the same unbatched fp64 shape the
reference runs.

Both this check and the wrapper gate the released attention dropout (0.1,
which balm's SelfAttention applies at eval time with no training-mode gate
-- a stochastic path that measured 1.88 run-to-run in fp32 on a
126-residue parent) to 0.0, restoring the eval semantics the module's own
nn.Dropout layers already have. The check asserts the released value
before gating; the gated path is bitwise stable run to run."""

import importlib.machinery
import importlib.util
import math
import os
import pathlib
import re
import sys

import numpy as np
import torch
from balm import BalmMoEForMaskedLM, BalmTokenizer, SelfAttention

RESIDUES = "ACDEFGHIKLMNPQRSTVWY"
UNIFORM = math.log(1 / 20)  # -3.00: what a model blind to the sequence would score


def read(path, identifier):
    lines = path.read_text().splitlines()
    return lines[lines.index(f">{identifier}") + 1]


def read_all(path):
    """Every record of a multi-record FASTA, in file order, as (id, sequence)."""
    records, name, buf = [], None, []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if name is not None:
                records.append((name, "".join(buf)))
            parts = line[1:].split()
            name, buf = (parts[0] if parts else ""), []
        elif line.strip():
            buf.append(line.strip().upper())
    records.append((name, "".join(buf)))
    return records


def load_wrapper():
    path = "/usr/local/bin/balm-moe"
    loader = importlib.machinery.SourceFileLoader("balm_moe", path)
    spec = importlib.util.spec_from_file_location("balm_moe", path, loader=loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def encode(tokenizer, sequence, device):
    """The checkpoint's own single-chain form -- the bare sequence, which the
    BalmTokenizer's template wraps in <cls> and <eos> itself -- with residue
    positions and the mask flags re-derived from the decoded tokens."""
    ids = tokenizer(sequence, return_tensors="pt")["input_ids"].to(device)
    tokens = tokenizer.convert_ids_to_tokens(ids[0].detach().cpu().tolist())
    positions = [i for i, token in enumerate(tokens)
                 if token in RESIDUES or token == tokenizer.mask_token]
    units = re.findall(r"<mask>|.", sequence)
    assert len(positions) == len(units), (len(positions), len(sequence))
    masked = torch.tensor([unit == "<mask>" for unit in units], device=device)
    return ids, positions, masked


def reference(model, tokenizer, ids, positions, allowed):
    """One masked forward pass per residue, unbatched: the (L, 20) renormalized
    log-probabilities and the off-vocabulary mass each row's renormalization
    discarded (the full-vocabulary distribution's mass outside the 20)."""
    rows, off = [], []
    with torch.inference_mode():
        for position in positions:
            one = ids.clone()
            one[0, position] = tokenizer.mask_token_id
            full = model(input_ids=one).logits[0, position].double().log_softmax(-1)
            rows.append(full[allowed].log_softmax(-1))
            off.append(float(1.0 - torch.exp(full[allowed]).sum()))
    return torch.stack(rows).cpu().numpy(), np.array(off)


out = pathlib.Path(sys.argv[1])
root = pathlib.Path(__file__).parent
device = "cuda" if torch.cuda.is_available() else "cpu"
module = load_wrapper()
path = os.environ["BALM_MOE_MODEL"]

model, loading_info = BalmMoEForMaskedLM.from_pretrained(path, output_loading_info=True)
tied = module.tied_keys(model, loading_info)
missing = sorted(set(loading_info["missing_keys"]) - tied)
print("load_keys", {"missing": missing, "tied_storage": sorted(tied),
                    "unexpected": loading_info["unexpected_keys"],
                    "mismatched": [key[0] for key in loading_info["mismatched_keys"]]})
assert not missing, missing
assert not loading_info["unexpected_keys"], loading_info["unexpected_keys"]
assert not loading_info["mismatched_keys"], loading_info["mismatched_keys"]
model = model.eval().to(device)
tokenizer = BalmTokenizer.from_pretrained(path)

# the released attention dropout, gated for eval semantics -- the same gate
# the wrapper applies, after asserting what the checkpoint released
attentions = [m for m in model.modules() if isinstance(m, SelfAttention)]
released = sorted({float(m.attn_dropout) for m in attentions})
assert released == [0.1], released
for attention in attentions:
    attention.attn_dropout = 0.0
assert not any(m.training for m in model.modules())
print(f"attention dropout: released value 0.1 in all {len(attentions)} SelfAttention layers "
      "(balm's released code applies it at eval time, with no training-mode gate); "
      "gated to 0.0 here as the wrapper does -- the eval semantics the layers' own "
      "nn.Dropout modules already have, weights untouched")

p0 = read(root / "sequences.fasta", "p0")
p1 = read(root / "sequences.fasta", "p1")
masked_sequence = read(root / "masked.fasta", "p0")
allowed = torch.tensor(tokenizer.convert_tokens_to_ids(list(RESIDUES)), device=device)

# fill: the model's own argmax infilling, reproduced independently, in fp32
masked_ids, masked_positions, _ = encode(tokenizer, masked_sequence, device)
with torch.inference_mode():
    logits = model(input_ids=masked_ids).logits[0][:, allowed]
    expected_fill = "".join(
        RESIDUES[int(logits[position].argmax(-1))]
        if int(masked_ids[0, position]) == tokenizer.mask_token_id else residue
        for position, residue in zip(masked_positions, masked_sequence.replace("<mask>", "M")))
assert (out / "filled.fasta").read_text().splitlines() == [">p0", expected_fill]
wrong = sum(a != b for a, b in zip(expected_fill, p0))
print(f"fill exactly matches independent argmax infilling; {wrong} of 5 masked positions differ from the parent")
assert wrong <= 2

# embed: the base encoder's last hidden state, mean-pooled over residues, in fp32
embeddings = np.load(out / "emb.npz")
assert list(embeddings["ids"]) == ["p0", "p1"]
assert embeddings["embeddings"].shape == (2, 640) and embeddings["embeddings"].dtype == np.float32
delta = 0.0
with torch.inference_mode():
    for row, sequence in ((0, p0), (1, p1)):
        ids, positions, _ = encode(tokenizer, sequence, device)
        pooled = model.balm_moe(input_ids=ids).last_hidden_state[0, torch.tensor(positions, device=device)].mean(0)
        delta = max(delta, float(np.max(np.abs(embeddings["embeddings"][row] - pooled.float().cpu().numpy()))))
assert delta < 1e-4, delta
print(f"embeddings match base-encoder residue pooling, max |delta| {delta:.2e}")

# matrix, in fp64: the CLI's npz (its route computes in float64, storing
# float32) against the unbatched reference, and the semantic gate -- the
# wrapper's own route rerun with model.double() against the same reference,
# where any algorithmic difference survives at the 1e-5 gate
model.double()
references, off_masses, columns_of = {}, {}, {}
for identifier, sequence in (("p0", p0), ("p1", p1)):
    ids, positions, _ = encode(tokenizer, sequence, device)
    references[identifier], off_masses[identifier] = reference(model, tokenizer, ids, positions, allowed)
    token_names = tokenizer.convert_ids_to_tokens(ids[0].detach().cpu().tolist())
    columns_of[identifier] = [RESIDUES.index(token_names[i]) for i in positions]
saved = np.load(out / "matrix.npz")
assert list(saved["ids"]) == ["p0", "p1"]
assert "".join(saved["amino_acids"]) == RESIDUES
cli_max = route_max = 0.0
for identifier, sequence in (("p0", p0), ("p1", p1)):
    actual = saved[identifier]
    assert actual.shape == (len(sequence), 20) and actual.dtype == np.float32
    assert np.abs(np.exp(actual.astype(np.float64)).sum(axis=1) - 1.0).max() < 1e-4, identifier
    cli_max = max(cli_max, float(np.max(np.abs(actual.astype(np.float64) - references[identifier]))))
    tokens = module.encode(tokenizer, sequence, device)
    # The route runs outside main()'s inference_mode, so it carries its own:
    # without it the forward builds a graph and .numpy() refuses to convert.
    with torch.inference_mode():
        route = module.residue_logp(model, tokenizer, tokens, allowed)
    route_max = max(route_max, float(np.max(np.abs(route.astype(np.float64) - references[identifier]))))
assert cli_max <= 1e-5, cli_max
assert route_max <= 1e-5, route_max
print(f"matrix matches the unbatched fp64 reference: CLI max |dp| {cli_max:.2e} "
      f"(float64 route, float32 npz); fp64 semantic route max |dp| {route_max:.2e} (gate 1e-5)")

# pll: the true-residue column sums of the same matrices
rows = [line.rstrip("\n").split("\t") for line in (out / "pll.tsv").open()]
assert rows[0] == ["id", "pll"] and [row[0] for row in rows[1:]] == ["p0", "p1"], rows
for row, identifier in ((1, "p0"), (2, "p1")):
    columns = columns_of[identifier]
    expected = float(references[identifier][np.arange(len(columns)), columns].sum())
    assert abs(float(rows[row][1]) - expected) < 0.05, (rows[row], expected)
print("pll matches the true-residue column sums of the reference matrices")

# the model means something: antibody parents score well above uniform
logps = [float(references[identifier][np.arange(len(columns_of[identifier])), columns_of[identifier]].mean())
         for identifier in ("p0", "p1")]
off_vocabulary = float(np.concatenate([off_masses[identifier] for identifier in ("p0", "p1")]).max())
print(f"mean true-residue log-probability {np.mean(logps):.4f} (uniform over 20 amino acids: {UNIFORM:.2f}); "
      f"off-vocabulary mass max {off_vocabulary:.4f}")
assert all(value > -2.9 for value in logps), logps

# the real workload: the 64-parent FLAIRR batch through the same matrix
# command, under the campaign's 1e-5 gate. The model is already in fp64 from
# the fixture's semantic pass above, and the batch is priced as two full
# passes: the CLI's (already run, its npz loaded below) and this unbatched
# fp64 reference per parent. A route rerun over the batch would be the
# third pass and does not fit the test's half hour; the route is the
# unbatched fp64 shape itself, so the fixture's rerun above already prices
# it -- here the CLI's float32 npz is held to the reference directly.
batch = read_all(root / "flairr_parents.fasta")
names = [name for name, _ in batch]
batch_saved = np.load(out / "batch_matrix.npz")
assert list(batch_saved["ids"]) == names
assert "".join(batch_saved["amino_acids"]) == RESIDUES
assert set(batch_saved.files) == {"ids", "amino_acids"} | set(names)
for name, sequence in batch:
    actual = batch_saved[name]
    assert actual.shape == (len(sequence), 20) and actual.dtype == np.float32, (name, actual.shape, actual.dtype)
    assert np.isfinite(actual).all(), name
batch_residues = sum(len(sequence) for _, sequence in batch)
batch_lengths = sorted(len(sequence) for _, sequence in batch)
print(f"batch npz: ids, amino_acids and one (L, 20) float32 matrix per id match the FASTA's "
      f"{len(batch)} parents ({batch_residues} residues, lengths {batch_lengths[0]}..{batch_lengths[-1]})", flush=True)
batch_cli_max, batch_off_max = 0.0, 0.0
logp_sum, logp_n = 0.0, 0
for n, (name, sequence) in enumerate(batch, 1):
    actual = batch_saved[name].astype(np.float64)
    assert np.abs(np.exp(actual).sum(axis=1) - 1.0).max() < 1e-4, name
    ids, positions, _ = encode(tokenizer, sequence, device)
    matrix, off = reference(model, tokenizer, ids, positions, allowed)
    batch_off_max = max(batch_off_max, float(off.max()))
    batch_cli_max = max(batch_cli_max, float(np.max(np.abs(actual - matrix))))
    true_columns = np.array([RESIDUES.index(residue) for residue in sequence])
    logp_sum += float(actual[np.arange(len(sequence)), true_columns].sum())
    logp_n += len(sequence)
    if n % 16 == 0 or n == len(batch):
        print(f"batch reference: {n} of {len(batch)} parents checked", flush=True)
batch_mean_logp = logp_sum / logp_n
assert batch_cli_max <= 1e-5, f"the batch's CLI exceeds the 1e-5 gate: {batch_cli_max:.2e}"
print(f"batch matrix matches the unbatched fp64 reference: CLI max |dp| {batch_cli_max:.2e} "
      f"(float64 route, float32 npz; gate 1e-5)")
print(f"batch mean true-residue log-probability {batch_mean_logp:.4f} "
      f"(uniform over 20 amino acids: {UNIFORM:.2f}); off-vocabulary mass max {batch_off_max:.4f}")
assert batch_mean_logp > -2.9, batch_mean_logp
print("ok")
