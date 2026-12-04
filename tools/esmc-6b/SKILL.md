---
name: esmc-6b
description: "ESM C 6B protein language model: pseudo-log-likelihoods, per-sequence embeddings, masked-position infilling, categorical-Jacobian contact maps, and per-position amino-acid matrices for protein sequences. Reach for it for a sequence score, an embedding, residue-residue contacts, or each position's full 20-amino-acid probability distribution when a structure is not needed, and for sequences up to 2046 residues."
metadata:
  version: 1.1.1
---
# esmc-6b

Image: `ghcr.io/brineylab/toolshed/esmc-6b:1.1.1`

ESM C with 6B parameters (`biohub/ESMC-6B`, 80 layers, 2560-dimensional, at pinned repository revision `94605596759c3216963f6b7e5ff7adc1994c95f0`), run through the ESM C port in `transformers`. Its commands and files are those of `esm2-650m` and `esmc-600m`, so the three compare directly. 1.1.1 adds `matrix` to 1.0.0's commands, computing it in float32: the stored bf16's 8-bit significand would leave the entries about 1e-2 from a float64 reference, so the command upcasts the stored bf16 weights at load — an exact cast — and the entries carry fp32 kernel noise, about 1e-6, the family's fp32 tools' own. It builds from the published 1.0.0 image by digest, whose layers already hold the pinned weights and the offline environment, with the program and the test layered on, so every other command keeps the stored bf16 and gives 1.0.0's numbers byte-for-byte. The image stores the weights converted to bf16 (upstream ships 25.4 GB of fp32 shards; bf16 is 12.7 GB), with `config.json` naming the dtype, so every command — not only `contacts` — loads the stored bf16, `matrix` alone upcasting it to float32.

## Commands

```bash
esmc pll --in seqs.fasta --out pll.tsv
esmc embed --in seqs.fasta --out emb.npz
esmc fill --in masked.fasta --out filled.fasta
esmc contacts --in seqs.fasta --out contacts.npz
esmc matrix --in seqs.fasta --out matrix.npz
```

Each takes `--device cuda` or `--device cpu`; the default is the GPU when one is visible.

## Inputs and outputs

- **In:** FASTA, one or more protein sequences in the 20 standard residues. The first word of each header is the sequence's id. For `fill`, write `<mask>` (or `_`, ESM C's short form) at each position to infill (`MKTAY<mask>AKQR`).
- **`pll`:** a TSV with a header line and columns `id`, `pll`. The pseudo-log-likelihood: each position masked in turn and the natural log-probability of the true residue there, summed over the sequence. It is negative; closer to 0 is more likely under the model. It grows in magnitude with length, so divide by length to compare sequences of different lengths.
- **`embed`:** an `.npz` with `ids` (strings, in input order) and `embeddings` (float32, shape `(n, 2560)`): the last layer, mean-pooled over residues (`<cls>` and `<eos>` excluded). Read it with `numpy.load`.
- **`fill`:** FASTA with the same ids, each mask replaced by the most likely of the 20 standard residues, all masks predicted in one pass.
- **`contacts`:** an `.npz` holding one `(L, L)` float32 array per id, the contact score map `oplm` computes from the categorical Jacobian (oplm commit `704e01f`, `src/oplm/eval/metrics/categorical_jacobian.py`): every residue substituted with each of the 20 canonical amino acids in oplm's order (no masking, the wild type included), the logit deltas from the unmasked sequence form an `(L, 20, L, 20)` tensor, which is centered over all four axes, symmetrized, reduced to `(L, L)` by the square root of the sum of squares over the two amino-acid axes, zeroed on the diagonal, APC-corrected, and symmetrized. The forward pass runs in bf16; the Jacobian and the reduction are fp32. `contacts` takes sequences of at most 818 residues (plm-evals' longest structure eval set) holding only the 20 canonical residues; others are refused, naming them.
- **`matrix`:** an `.npz` with `ids` (strings, in input order), `amino_acids` (the 20 standard residues in the fixed order `ACDEFGHIKLMNPQRSTVWY`), and one float32 `(L, 20)` array per id: each residue masked in turn, all other positions unmodified, the natural log-probability of each of the 20 standard residues at that position, one row per masked position in sequence order. Rows are normalized over exactly the 20 columns (`log_softmax` in float32 over the selected logits), so each row exponentiates to 1; the true-residue entry therefore sits slightly above `pll`'s full-vocabulary log-probability by the mass the model places off the 20 standard residues (special and rare tokens; measured in the test). `matrix` computes in float32: the command upcasts the stored bf16 weights to float32 at load — an exact cast — so the forward pass, the column selection, and the softmax all run in float32 and the entries carry fp32 kernel noise (about 1e-6 against the float64 reference in the test), not the stored bf16's (about 1e-2). The 20 columns' token ids come from single-residue encoding, the family's own tokenizer convention. `matrix` takes only the 20 standard residues and the model's 2046-position limit; ids must be unique. It prints its own timing lines (`model_load_seconds=`, `compute_seconds=`, `residues_per_second=`, `peak_gpu_memory_gib=`); no other command prints anything.

## Compute

One GPU with room for the model, any of the cluster's, with NVIDIA driver 580 or newer (the image is CUDA 13); the stored bf16 weights alone are 12.7 GB and the batched forward passes on top put the longest sequences around 20 GB, while `matrix` upcasts the weights to 25.4 GB of float32, its peak measuring 24.4 GiB on the test fixture and rising with sequence length — the cluster's A100s and L40Ss are comfortable. `pll` and `matrix` each cost one forward pass per residue, 32 masked copies at a time, so they are the slow commands: measured on an A100, `matrix`'s own lines print a 6.0 s model load and 5.4 s of compute for the test fixture's 112 residues (20.6 residues per second in float32), the whole command 16.9 s of wall clock, and `pll`'s whole wall clock measured 10.3 s on the same fixture, load included — rising superlinearly with length, so count minutes per 1000-residue sequence and submit long FASTAs as jobs. `embed` and `fill` are one pass per sequence, seconds each (9.9 s and 8.6 s measured, load included). `contacts` costs 20 forward passes per residue plus one, 64 substituted residues at a time: measured on an A100, 42.8 s of wall clock for ubiquitin and lysozyme together (205 residues, 4,100 substitutions, the model's load included), about 0.2 s per residue at these lengths and about half an hour at 818 residues, where its fp32 Jacobian alone is 1.1 GB. CPU is not practical at this size.

## Running it

On a laptop, from the directory holding `seqs.fasta` (drop `--device` without a GPU):

```bash
podman run --rm --device nvidia.com/gpu=all -v "$PWD":/work -w /work \
  ghcr.io/brineylab/toolshed/esmc-6b:1.1.1 esmc pll --in seqs.fasta --out pll.tsv
```

On a Slurm cluster with pyxis:

```bash
srun --gres=gpu:1 --container-image=ghcr.io#brineylab/toolshed/esmc-6b:1.1.1 \
  --container-mounts="$PWD":/work --container-workdir=/work esmc matrix --in seqs.fasta --out matrix.npz
```

## Gotchas

- `_` in a sequence is a mask, not a gap.
- A sequence longer than 2046 residues is refused, naming it; the model has 2048 positions. `contacts` refuses earlier, at 818 residues. `contacts` and `matrix` refuse a sequence holding anything but the 20 standard residues, naming them.
- With an NVIDIA driver older than 580 the GPU is not usable and the default device falls back to CPU, many times slower; `--device cuda` then fails rather than fall back.
- Sequences run one at a time: a large FASTA through `pll`, `contacts` or `matrix` is hours, so submit it as a job, not an interactive `srun`.
- `fill` predicts all masks at once, each without seeing the others' predictions.
- Only `matrix` prints to stdout, its timing lines (`model_load_seconds=`, `compute_seconds=`, `residues_per_second=`, `peak_gpu_memory_gib=`); every other command's output is unchanged from the previous version.
- The image's weights are the upstream fp32 shards (from the pinned revision `94605596759c3216963f6b7e5ff7adc1994c95f0`) converted to bf16 (round-to-nearest-even, so bitwise what `from_pretrained(dtype=bfloat16)` would load), and `config.json` names bfloat16: every command loads the stored bf16 — `matrix` alone upcasting it to float32 at load, an exact cast — where `esmc-600m` keeps the upstream fp32 for `pll`, `embed`, and `fill`.
- `contacts`'s test compares its maps to a reference computed once with oplm's own `compute_categorical_jacobian` and `categorical_jacobian_to_contact_map` at commit `704e01f` on the same weights in bf16 (`test/contacts-reference.npz`, beside the fixture `test/contacts.fasta`, whose two sequences cross the mutation-batch threshold many times over: 1,520 and 2,580 substitutions at 64 per forward pass). The check is exact symmetry plus a tolerance for GPU kernel noise: Pearson r >= 0.98 over the map and >= 0.8 top-L long-range overlap (pairs with |i - j| >= 24, oplm's long-range separation).
- `matrix`'s test checks it three ways: the npz layout and normalization; every entry against an independent unbatched reference recomputed in double precision (one masked forward pass per residue, on the GPU when one is visible, else the CPU, positions and columns derived from the tokenizer directly, sharing no code with the wrapper's batching loop; max per-entry probability delta under 1e-3, the fp32 compute's own kernel noise, measured far below in the test); and `pll` reproducing `test/pll-reference.tsv`, the published `esmc-6b@1.0.0`'s own values on the same fixture, within 0.5 nats per sequence (pll's bf16 sum rounds at a quarter-nat).
- The weights' license is the one on the `biohub/ESMC-6B` model card (MIT when this image was built); earlier ESM C releases under EvolutionaryScale were non-commercial, so check which one a citation names. The image carries Biohub's `LICENSE.md` and `THIRD_PARTY_NOTICE.md` beside the weights.
