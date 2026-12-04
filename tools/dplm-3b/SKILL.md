---
name: dplm-3b
description: "DPLM v1 3B protein language model (airkingbd/dplm_3b): residue-residue contact maps computed exactly as oplm does, by the categorical-Jacobian pipeline, and per-position amino-acid matrices. Reach for it when plm-evals needs a contact map or each position's 20-amino-acid probability distribution for DPLM."
metadata:
  version: 1.1.0
---
# dplm-3b

Image: `ghcr.io/brineylab/toolshed/dplm-3b:1.1.0`

DPLM v1, the sequence model (36 layers, 2560-dimensional, about 2.8B parameters), from `airkingbd/dplm_3b`, run through the modeling code vendored from bytedance/dplm. Two commands: `contacts`, which turns sequences into contact maps exactly the way oplm computes them, and `matrix`, which turns them into each position's full 20-amino-acid probability distribution. The weights are in the image, stored exactly as released (four fp32 shards, 11.4 GB); `contacts` casts them to bf16 as it loads, `matrix` keeps the stored fp32. It needs no network.

## Commands

```bash
dplm contacts --in seqs.fasta --out contacts.npz
dplm matrix --in seqs.fasta --out matrix.npz
```

Each takes `--device cuda` or `--device cpu`; the default is the GPU when one is visible.

## Inputs and outputs

- **In:** FASTA, protein sequences in the 20 canonical amino acids; anything else is refused, naming the sequence. The first word of each header is the id. Up to 1024 residues (the model's positions, less `<cls>` and `<eos>`); the eval sets stay within 818.
- **`contacts`:** an `.npz` holding one `(L, L)` float32 array per id, `L` that sequence's length: residue-residue contact scores, residues only, no rows or columns for special tokens. Read it with `numpy.load`; higher means more contact-like.
- **`matrix`:** an `.npz` with `ids` (strings, in input order), `amino_acids` (the 20 standard residues in the fixed order `ACDEFGHIKLMNPQRSTVWY`), and one float32 `(L, 20)` array per id: each residue masked in turn, all other positions unmodified, the natural log-probability of each of the 20 standard residues at that position. Rows are normalized over exactly the 20 columns (`log_softmax` over the selected logits), so each row exponentiates to 1; the true-residue entry therefore sits slightly above a full-vocabulary log-probability by the mass the model places off the 20 standard residues (its X/B/U/Z/O, punctuation and special tokens; measured in the test). The 20 columns' token ids come from single-residue encoding; ids must be unique. `matrix` is computed at the stored fp32 — `contacts` alone runs bf16 — and it prints its own timing lines (`model_load_seconds=`, `compute_seconds=`, `residues_per_second=`, `peak_gpu_memory_gib=`); `contacts` prints nothing.

**The contacts computation** is oplm's, from briney/oplm at commit `704e01f5ed4b8322bb82e0c961b2c16361c47fa2`, both functions vendored verbatim under `src/oplm/`: the weights and every forward pass run in bf16, the logits are cast to fp32, and the categorical Jacobian `J[i, a, j, b]` — the change in position `j`'s logit for amino acid `b` when position `i` is substituted to amino acid `a` — is built over all positions with both amino-acid axes in oplm's `CANONICAL_AMINO_ACIDS` order, mapped to DPLM's own token ids (they are DPLM vocab ids 4-23, in that order). Substituting the wild-type residue gives a zero row, which is kept; nothing is masked; 20 mutants go in one forward pass. The reduction is `categorical_jacobian_to_contact_map`'s, in order: mean-center over all four axes, symmetrize the 4-D tensor, square root of the sum of squares over the two amino-acid axes, zero the diagonal, average-product correction, symmetrize. Never INT8 or any other quantization.

**The matrix computation** is the masked-LM reading of DPLM: DPLM is a masked diffusion model, so with every other residue visible, one masked position's logits are exactly one conditional denoising step. Each residue is masked in turn (32 masked copies per forward pass), the 20 standard-residue columns are selected before the `log_softmax`, and nothing else in the sequence is touched.

## Compute

One GPU, any of the cluster's, with NVIDIA driver 580 or newer (the image is CUDA 13), and about 10 GB of GPU memory for `contacts` (bf16 weights plus the fp32 Jacobian); `matrix` needs about 12 GB (the fp32 weights, which load serially from the four shards, and small batches; its measured peak on the test fixture is 11.2 GiB). The Jacobian costs `L x 20` mutants in batches of 20, plus one wild-type pass, each forward pass of batch 20: measured on an A100, the 76-residue test fixture's whole wall clock is 11.9 s and 12.5 s across two runs (Python and torch's imports and the model's 2.9 s load from its four shards included), and about 12 min at 818 residues on that mutant count. `matrix` costs one forward pass per residue, 32 masked copies at a time — a twentieth of `contacts`' mutant count: its own lines print a 2.9 s model load and 2.7 s of compute for the test fixture's 112 residues (42 residues per second), the whole command 8.9 s of wall clock, and about 40 s at 818 residues. A few short sequences are fine on CPU, many times slower.

## Running it

On a laptop, from the directory holding `seqs.fasta` (drop `--device` without a GPU):

```bash
podman run --rm --device nvidia.com/gpu=all -v "$PWD":/work -w /work \
  ghcr.io/brineylab/toolshed/dplm-3b:1.1.0 dplm contacts --in seqs.fasta --out contacts.npz
```

On a Slurm cluster with pyxis:

```bash
srun --gres=gpu:1 --container-image=ghcr.io#brineylab/toolshed/dplm-3b:1.1.0 \
  --container-mounts="$PWD":/work --container-workdir=/work dplm matrix --in seqs.fasta --out matrix.npz
```

## Gotchas

- **The image ships the released fp32 shards** (four `pytorch_model-*.bin`, 11.4 GB, each sha256-pinned in the build, one layer per shard); `contacts` casts them to bf16 at load with `torch_dtype=bfloat16` — the same cast, on the same bytes, that the test's reference map was computed with, so the loaded weights are bit-identical to the reference's — while `matrix` loads the stored fp32 untouched. Never re-quantize further; this is the model's full precision, not INT8 or any other quantization.
- **Licenses.** The weights (`airkingbd/dplm_3b`) carry no license of their own; this tool publishes them under CONTRIBUTING's rule 2, on the official code repository's license: github.com/bytedance/dplm is Apache-2.0, and its license is copied into the image at `/opt/model/LICENSE`. The vendored modeling code (`/opt/src/dplm_modeling_esm.py`) is from that repository, commit `8a2e15e53416b4536f03f79ad1f6f6a9cbd5e19d`, with its byprot registration lines removed, its transformers import made explicit, and one bf16 fix: the rotary rotation's fp32 cos/sin promote query and key to fp32 while the value stays bf16, a mix `scaled_dot_product_attention` refuses, so the rotated query and key are cast back to bf16 (the rotation itself stays fp32; the forward runs in bf16, the precision the weights are loaded in). That cast is dtype-preserving, so the double-precision reference pass runs unmodified.
- **`contacts` test tolerance.** `test/run.sh` compares the fixture's map against a reference computed once, in a campaign run, with oplm's own `compute_categorical_jacobian` and `categorical_jacobian_to_contact_map` at commit `704e01f5ed4b8322bb82e0c961b2c16361c47fa2` on the same weights in bf16 (committed as `test/reference.npz`, float16). It requires exact symmetry, Pearson r >= 0.98, and top-L long-range overlap >= 0.8 (long-range: `|i - j| >= 24`, oplm's separation), allowing GPU kernel noise.
- **`matrix`'s test** checks it two ways: the npz layout and normalization; and every entry against an independent unbatched reference recomputed in double precision (one masked forward pass per residue with `model.double()`, on the GPU when one is visible, else the CPU, positions derived from the tokenizer's own decoded token list and columns from single-residue encoding, sharing no code with the wrapper's batching loop; max per-entry probability delta under 1e-3). The same reference gates the artifact as trained: the mean true-residue log-probability must sit above ln(1/20) = -3.00 (at or near it is a finding to explain, not a pass), and the true-residue entries must sit above the full-vocabulary log-probabilities by the off-vocabulary mass, under 0.05 nats per residue. The double-precision reference holds 22 GB on the GPU, so the test needs one of the cluster's 80 GB cards.
- **The fixtures cross the batching thresholds**: contacts' 76 residues x 20 amino acids = 1520 mutants = 76 forward passes, and matrix's 112 residues over three sequences = 4 masked batches, so both batch loops run many times, not once.
- A sequence longer than 1024 residues is refused, naming it; the model has 1026 positions. The eval sets stay within 818.
- With an NVIDIA driver older than 580 the GPU is not usable and the default device falls back to CPU, many times slower; `--device cuda` then fails rather than fall back.
- Sequences run one at a time: a large FASTA through `contacts` is many minutes per sequence at full length, so submit it as a job, not an interactive `srun`.
