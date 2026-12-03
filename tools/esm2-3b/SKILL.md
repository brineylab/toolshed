---
name: esm2-3b
description: "ESM-2 3B protein language model: pseudo-log-likelihoods, per-sequence embeddings, masked-position infilling, categorical-Jacobian contact maps, and per-position amino-acid matrices for protein sequences. Reach for it for a sequence score, an embedding, residue-residue contacts, or each position's full 20-amino-acid probability distribution when a structure is not needed, and for sequences up to 1022 residues."
metadata:
  version: 1.1.0
---
# esm2-3b

Image: `ghcr.io/brineylab/toolshed/esm2-3b:1.1.0`

ESM-2 with 3B parameters (`facebook/esm2_t36_3B_UR50D`, 36 layers, 2560-dimensional), run through `transformers`. The weights are in the image; it needs no network. Its commands and files are those of `esm2-650m`, so the two compare directly.

## Commands

```bash
esm2 pll --in seqs.fasta --out pll.tsv
esm2 embed --in seqs.fasta --out emb.npz
esm2 fill --in masked.fasta --out filled.fasta
esm2 contacts --in seqs.fasta --out contacts.npz
esm2 matrix --in seqs.fasta --out matrix.npz
```

Each takes `--device cuda` or `--device cpu`; the default is the GPU when one is visible.

## Inputs and outputs

- **In:** FASTA, one or more protein sequences in the 20 standard residues. The first word of each header is the sequence's id. For `fill`, write `<mask>` at each position to infill (`MKTAY<mask>AKQR`).
- **`pll`:** a TSV with a header line and columns `id`, `pll`. The pseudo-log-likelihood: each position masked in turn and the natural log-probability of the true residue there, summed over the sequence. It is negative; closer to 0 is more likely under the model. It grows in magnitude with length, so divide by length to compare sequences of different lengths.
- **`embed`:** an `.npz` with `ids` (strings, in input order) and `embeddings` (float32, shape `(n, 2560)`): the last layer, mean-pooled over residues (`<cls>` and `<eos>` excluded). Read it with `numpy.load`.
- **`fill`:** FASTA with the same ids, each `<mask>` replaced by the most likely of the 20 standard residues, all masks predicted in one pass.
- **`contacts`:** an `.npz` holding one `(L, L)` float32 array per id, the contact score map `oplm` computes from the categorical Jacobian (oplm commit `704e01f`, `src/oplm/eval/metrics/categorical_jacobian.py`): every residue substituted with each of the 20 canonical amino acids in oplm's order (no masking, the wild type included), the logit deltas from the unmasked sequence form an `(L, 20, L, 20)` tensor, which is centered over all four axes, symmetrized, reduced to `(L, L)` by the square root of the sum of squares over the two amino-acid axes, zeroed on the diagonal, APC-corrected, and symmetrized. The forward pass runs in bf16; the Jacobian and the reduction are fp32. `contacts` takes only the 20 canonical residues, and the model takes at most 1022 of them — plm-evals' longest structure eval set is 818.
- **`matrix`:** an `.npz` with `ids` (strings, in input order), `amino_acids` (the 20 standard residues in the fixed order `ACDEFGHIKLMNPQRSTVWY`), and one float32 `(L, 20)` array per id: each residue masked in turn, all other positions unmodified, the natural log-probability of each of the 20 standard residues at that position. Rows are normalized over exactly the 20 columns (`log_softmax` over the selected logits), so each row exponentiates to 1; the true-residue entry therefore sits slightly above `pll`'s full-vocabulary log-probability by the mass the model places off the 20 standard residues (special and rare tokens; measured in the test, under 0.02 nats per residue for trained ESM-2). `matrix` takes only the 20 standard residues and the model's 1022-position limit; ids must be unique. It prints its own timing lines (`model_load_seconds=`, `compute_seconds=`, `residues_per_second=`, `peak_gpu_memory_gib=`); no other command prints anything.

## Compute

One GPU, any of the cluster's, with NVIDIA driver 580 or newer (the image is CUDA 13); the model alone is 5.7 GB in bf16, about 6 GB of GPU memory at the longest sequence. `pll` and `matrix` each cost one forward pass per residue, 32 masked copies at a time; `embed` and `fill` are one pass per sequence; `contacts` costs 20 forward passes per residue plus one, 20 substituted residues at a time, so its cost grows with the square of the length. On an A100: loading the model adds about 15 s (bf16), the three-sequence fixture (112 residues) runs `pll` in about 5 s, and `contacts` on the 76-residue ubiquitin takes about 6 s — about 11 min at 818 residues, extrapolated on that square law, where the fp32 Jacobian alone is 1.1 GB. The first command on a machine also assembles the image's eighty-six weight chunks into the two verified shards under the system's temp directory (11.4 GB, cached there for the next run, a minute of disk); loading the model adds about 45 s in fp32 (`pll`, `embed`, `fill`, `matrix`). A few short sequences are fine on CPU, many times slower.

## Running it

On a laptop, from the directory holding `seqs.fasta` (drop `--device` without a GPU):

```bash
podman run --rm --device nvidia.com/gpu=all -v "$PWD":/work -w /work \
  ghcr.io/brineylab/toolshed/esm2-3b:1.1.0 esm2 matrix --in seqs.fasta --out matrix.npz
```

On a Slurm cluster with pyxis:

```bash
srun --gres=gpu:1 --container-image=ghcr.io#brineylab/toolshed/esm2-3b:1.1.0 \
  --container-mounts="$PWD":/work --container-workdir=/work esm2 matrix --in seqs.fasta --out matrix.npz
```

## Gotchas

- The mask token is `<mask>`, lowercase as written; other residue letters are case-insensitive.
- A sequence longer than 1022 residues is refused, naming it; the model has 1024 positions. `contacts` and `matrix` refuse a sequence holding anything but the 20 standard residues, naming them.
- With an NVIDIA driver older than 580 the GPU is not usable and the default device falls back to CPU, many times slower; `--device cuda` then fails rather than fall back.
- Sequences run one at a time: a large FASTA through `pll`, `contacts` or `matrix` is one or 20 passes per residue, so submit it as a job, not an interactive `srun`.
- `fill` predicts all masks at once, each without seeing the others' predictions.
- The weights ship as eighty-six sha256-verified 128 MiB chunks of the two released fp32 shards (each shard pinned twice: per chunk at build, whole at load); the first command assembles them into the 11.4 GB of shards cached under the system's temp directory (`TMPDIR`; set it to a bigger scratch if the node's `/tmp` is small), so a node needs that much room once.
- `contacts`'s test compares its map to a reference computed once with oplm's own `compute_categorical_jacobian` and `categorical_jacobian_to_contact_map` at commit `704e01f` on the same weights in bf16 (`test/contacts-reference.npz`, beside the fixture `test/contacts.fasta`, whose 76-residue ubiquitin crosses the mutation-batch threshold many times over: 1,520 substitutions at 20 per forward pass). The check is exact symmetry plus a tolerance for GPU kernel noise: Pearson r >= 0.98 over the map and >= 0.8 top-L long-range overlap (pairs with |i - j| >= 24, oplm's long-range separation).
- Only `matrix` prints to stdout, its timing lines (`model_load_seconds=`, `compute_seconds=`, `residues_per_second=`, `peak_gpu_memory_gib=`); every other command's output is unchanged from the previous version.
- `matrix`'s test checks it three ways: the npz layout and normalization; every entry against an independent unbatched reference recomputed in double precision (one masked forward pass per residue, positions and columns derived from the tokenizer directly, sharing no code with the batching loop — its weights load through the wrapper's own sha256-pinned shard assembly, weight loading only; max per-entry probability delta under 1e-3, measured far below); and `pll` reproducing `test/pll-reference.tsv`, the published 1.0.0's own values on the same fixture, within 0.05 nats per sequence.
- The weights are MIT-licensed: the `facebook/esm2_t36_3B_UR50D` model card declares `license: mit`, and Meta's ESM code repository (facebookresearch/esm) is MIT. The upstream `LICENSE` is shipped beside the weights at `/opt/model/LICENSE`, committed in `model/`.
