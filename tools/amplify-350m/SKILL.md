---
name: amplify-350m
description: "AMPLIFY 350M protein language model: pseudo-log-likelihoods, per-sequence embeddings, masked infilling, and per-position amino-acid matrices for protein sequences. Reach for it for a sequence score, an embedding, or each position's full 20-amino-acid probability distribution when a structure is not needed, and for sequences up to 2046 residues."
metadata:
  version: 1.0.1
---
# amplify-350m

Image: `ghcr.io/brineylab/toolshed/amplify-350m:1.0.1`

AMPLIFY 350M (`chandar-lab/AMPLIFY_350M`, 32 layers, 960-dimensional, 354,008,667 parameters) — the masked-LM protein language model of Fournier et al., "Protein Language Models: Is Scaling Necessary?" (bioRxiv 2024.09.23.614603), pre-trained on UniRef100, OAS, and SCOP (UR100P). The model code is upstream's own single file, vendored under `model/amplify/` with two patches: its xformers dependency is removed — `SwiGLU` is reproduced with xformers' exact packed layout and `memory_efficient_attention` is replaced by `scaled_dot_product_attention`, the path upstream itself takes on CPU — so the image carries no xformers and runs on GPU and CPU alike; and the attention output is folded back with `reshape` where upstream writes `view`, which breaks on `scaled_dot_product_attention`'s float64 and CPU math backend (`reshape` is a view wherever upstream's `view` works and a copy otherwise, so no number changes). The weights are in the image; it needs no network.

## Commands

```bash
amplify-350m pll --in seqs.fasta --out pll.tsv
amplify-350m embed --in seqs.fasta --out emb.npz
amplify-350m fill --in masked.fasta --out filled.fasta
amplify-350m matrix --in seqs.fasta --out matrix.npz
```

Each takes `--device cuda` or `--device cpu`; the default is the GPU when one is visible.

## Inputs and outputs

- **In:** FASTA, one or more protein sequences. The first word of each header is the sequence's id. `pll`, `embed` and `fill` take the vocabulary's letters — the 20 standard residues, `B`, and the `|` separator token, with anything else read as `<unk>`; `matrix` takes only the 20 standard residues. For `fill`, write `<mask>` at each position to infill (`MKTAY<mask>AKQR`).
- **`pll`:** a TSV with a header line and columns `id`, `pll`. The pseudo-log-likelihood: each position masked in turn and the natural log-probability of the true residue there, over the full 27-token vocabulary, summed over the sequence. It is negative; closer to 0 is more likely under the model. It grows in magnitude with length, so divide by length to compare sequences of different lengths.
- **`embed`:** an `.npz` with `ids` (strings, in input order) and `embeddings` (float32, shape `(n, 960)`): the last encoder layer's output, mean-pooled over residues (`<bos>` and `<eos>` excluded). Read it with `numpy.load`.
- **`fill`:** FASTA with the same ids, each `<mask>` replaced by the most likely of the 20 standard residues, all masks predicted in one pass.
- **`matrix`:** an `.npz` with `ids` (strings, in input order), `amino_acids` (the 20 standard residues in the fixed order `ACDEFGHIKLMNPQRSTVWY`), and one float32 `(L, 20)` array per id: each residue masked in turn, all other positions unmodified, the natural log-probability of each of the 20 standard residues at that position. Rows are normalized over exactly the 20 columns (`log_softmax` over the selected logits), so each row exponentiates to 1; the true-residue entry therefore sits slightly above `pll`'s full-vocabulary log-probability by the mass the model places off the 20 standard residues (`<pad> <unk> <mask> <bos> <eos>`, the `|` separator, and `B`; measured in the test, under 0.02 nats per residue). `matrix` takes only the 20 standard residues and the rotary table's 2048-position limit, so at most 2046 residues; ids must be unique. It prints its own timing lines (`model_load_seconds=`, `compute_seconds=`, `residues_per_second=`, `peak_gpu_memory_gib=`); no other command prints anything.

## Compute

About 1.4 GB of GPU memory for the fp32 weights (as released; every command runs fp32; the test's `matrix` peaked at 1.46 GiB), and every command runs on CPU in minutes if that is what a machine has. `pll` and `matrix` each cost one forward pass per residue, 32 masked copies at a time; `embed` and `fill` are one pass per sequence. Measured on an A100, `matrix` ran the three-sequence fixture (112 residues) at 205 residues/s — about half a second of compute — with the model's load about six seconds on top.

## Running it

On a laptop, from the directory holding `seqs.fasta` (drop `--device` without a GPU):

```bash
podman run --rm --device nvidia.com/gpu=all -v "$PWD":/work -w /work \
  ghcr.io/brineylab/toolshed/amplify-350m:1.0.1 amplify-350m matrix --in seqs.fasta --out matrix.npz
```

On a Slurm cluster with pyxis:

```bash
srun --gres=gpu:1 --container-image=ghcr.io#brineylab/toolshed/amplify-350m:1.0.1 \
  --container-mounts="$PWD":/work --container-workdir=/work amplify-350m matrix --in seqs.fasta --out matrix.npz
```

## Gotchas

- The mask token is `<mask>`, lowercase as written; other residue letters are case-insensitive.
- The vocabulary is 27 tokens: `<pad> <unk> <mask> <bos> <eos>`, the `|` separator, the 20 standard residues in frequency order, and `B`. `B` (asparagine/aspartate) and the `|` separator are scored by `pll` and seen by `embed` and `fill`, but `matrix` refuses them with every other non-standard letter — its columns are the 20 standard residues.
- A sequence longer than 2046 residues is refused, naming it; the rotary embedding table covers 2048 positions, `<bos>` and `<eos>` included. `matrix` refuses a sequence holding anything but the 20 standard residues, naming them.
- With an NVIDIA driver older than 580 the GPU is not usable and the default device falls back to CPU; `--device cuda` then fails rather than fall back. For this model the CPU fallback is merely slow, not hopeless — upstream's own code takes the same path on CPU.
- Sequences run one at a time: a large FASTA through `pll` or `matrix` is one pass per residue, so submit it as a job, not an interactive `srun`.
- `fill` predicts all masks at once, each without seeing the others' predictions.
- The state dict loads `strict=True` into the vendored model, which is the strongest statement that the patch changed no parameter: the released checkpoints store `ffn.w12.weight` and `ffn.w3.weight` per block, exactly xformers' packed SwiGLU (`w1, w2 = unbind(w12.weight.view(2, hidden, in), 0)`, then `w3(silu(x1) * x2)` per xformers' own `swiglu_op.py`), and the vendored `SwiGLU` reproduces that layout and arithmetic. The parameter count the two tensors imply (354,008,667) matches the checkpoint.
- `matrix`'s test checks it three ways: the npz layout and normalization; every entry against an independent unbatched reference recomputed in double precision (one masked forward pass per residue, on the GPU when one is visible, else the CPU, positions and columns derived from the vocabulary file directly, sharing no code with the wrapper's batching loop; max per-entry probability delta under 1e-3); and `pll` agreeing with the same reference within 0.05 nats per sequence. It also verifies the weights' sha256 against `test/weights.sha256` and gates the model as trained (ubiquitin pll per residue above -3.0, the ln(1/20) uniform floor — a natural chain near that floor would be a finding to explain, not a pass).
- The weights are MIT-licensed: the `chandar-lab/AMPLIFY_350M` model card declares `license: mit`, and the AMPLIFY repository (github.com/chandar-lab/AMPLIFY) is MIT. The upstream `LICENSE` is shipped beside the weights at `/opt/model/LICENSE`, committed in `model/`.
