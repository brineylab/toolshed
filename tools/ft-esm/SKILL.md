---
name: ft-esm
description: "ft-ESM antibody language model: pseudo-log-likelihoods, per-sequence embeddings, masked infilling, and per-position amino-acid matrices for single antibody chains. Reach for it to score, embed, or infill an individual chain, or to compute its per-position mutation profile."
metadata:
  version: 1.0.0
---
# ft-esm

Image: `ghcr.io/brineylab/toolshed/ft-esm:1.0.0`

ft-ESM (`transformers`' ESM-2 implementation), the 650M-parameter ESM-2 model (33 layers, 1280-dimensional) further trained on antibodies: fine-tuned on paired antibody sequences from Jaffe et al. by the BALM-paper codebase. Hugging Face `brineylab/ft-ESM` revision `6594c8b61de11d6cfe2e6e7a00b380b19ba6a0a7` is in the image as safetensors, and no network is needed. Each input is one antibody chain, in ESM-2's own single-sequence form.

## Commands

```bash
ft-esm pll --in sequences.fasta --out pll.tsv
ft-esm embed --in sequences.fasta --out emb.npz
ft-esm fill --in masked.fasta --out filled.fasta
ft-esm matrix --in sequences.fasta --out matrix.npz
```

Each takes `--device cuda` or `--device cpu`; the default is the GPU when one is visible.

## Inputs and outputs

- **In:** a FASTA of single chains under `--in`, in the protein tools' convention. The first word of each header is its id; ids must be unique. Sequences contain the 20 standard amino acids; `fill` accepts `<mask>` at positions to infill. A chain has at most **1024 residues**: ESM-2's own single-sequence form spends `<cls>` + L residues + `<eos>` = L+2 of the 1026 position embeddings.
- **`pll`:** TSV with header `id`, `pll`. Every residue is masked independently and the true residue's natural log-probability is summed. Divide by chain length when comparing lengths.
- **`embed`:** `.npz` with `ids` in input order and float32 `(n, 1280)` `embeddings`: the base encoder's last hidden layer mean-pooled over all residue positions, excluding the special tokens.
- **`fill`:** FASTA with one completed sequence per input id. Every `<mask>` is independently replaced by its highest-probability standard amino acid in one forward pass, while every unmasked residue remains unchanged.
- **`matrix`:** `.npz` with `ids`; `amino_acids`, the 20-element column order `ACDEFGHIKLMNPQRSTVWY`; and one float32 `(L, 20)` array per id. Every residue is masked independently in batches of 32, with all other positions unmodified. The entries are natural log-probabilities of the 20 standard amino acids at that position: the full-vocabulary masked-LM distribution restricted to the 20 standard-amino-acid columns and renormalized over them, so each row exponentiates to probability 1 and whatever probability the vocabulary assigns to its non-amino-acid tokens is discarded (the test's record reports that off-vocabulary mass). Rows are in input order, one per residue, with no separator row.

## Compute

One NVIDIA GPU with driver 580 or newer (CUDA 13 image). The 2.6 GB safetensors checkpoint is loaded in fp32; `pll` and `matrix` then run the model in float64 — the shed's four-layer sapiens stack measured max |dp| 1.21e-05 in fp32 against an unbatched float64 reference on the real 64-parent FLAIRR batch, past the 1e-5 gate this matrix is held to, and this thirty-three-layer stack only adds rounding — and store float32, while `embed` and `fill` stay in fp32. `pll` and `matrix` cost one forward pass per residue, in batches of 32 masked sequence copies; `embed` and `fill` cost one forward pass per sequence. Each command prints measured model-load and compute seconds, residue throughput, GPU name and peak GPU memory; `results/ft-esm/1.0.0.txt` contains the hardware measurements.

## Running it

On a laptop, from the directory holding the FASTAs (drop `--device` without a GPU):

```bash
podman run --rm --device nvidia.com/gpu=all -v "$PWD":/work -w /work \
  ghcr.io/brineylab/toolshed/ft-esm:1.0.0 ft-esm matrix --in sequences.fasta --out matrix.npz
```

On a Slurm cluster with pyxis:

```bash
srun --gres=gpu:1 --container-image=ghcr.io#brineylab/toolshed/ft-esm:1.0.0 \
  --container-mounts="$PWD":/work --container-workdir=/work ft-esm pll --in sequences.fasta --out pll.tsv
```

## Gotchas

- **Single-chain input is ESM-2's own form.** The model card documents the paired fine-tuning form ("The tokenizer expects sequences formatted as: `HEAVY_CHAIN<cls><cls>LIGHT_CHAIN`"); a lone chain has no partner to join, and none is invented — the tool feeds the bare sequence through the checkpoint's own ESM-2 tokenizer, whose template wraps it in `<cls>` and `<eos>` (exactly the unpaired route the lab's evaluation harness takes for this model family). That is the ablang2 pattern this checkpoint's lineage fits: single-sequence pre-training (ESM-2 on UniRef), then paired fine-tuning. The 33-token vocabulary is ESM-2's with `<null_1>` at 31; no chain-pair separator is used.
- **`token_dropout` is on, as ESM-2 released it.** With it, a masked position's embedding is zeroed and the rest are scaled by `(1 - observed mask ratio) / (1 - 0.12)`; this is deterministic at inference (the same ESM-2 behavior the shed's `esm2-*` tools run) and the check reproduces every command through the same model code, so nothing differs for it.
- The test's fixtures are two FLAIRR heavy-chain parents, 119 and 121 residues — each crosses the wrapper's 32-mask batching threshold four times — and the real 64-parent FLAIRR batch (7,828 residues, lengths 115..127), which the same `matrix` command must also serve. `fill` masks five conserved framework positions of the 119-residue parent (the N-terminal valine, the invariant cysteine, the two conserved tryptophans, and the C-terminal serine) and requires at most two of the five to differ from the parent. An independent unbatched fp64 reference — one masked forward per residue, full-vocabulary log-softmax renormalized over the 20 columns — reproduces `matrix` within 1e-5 on the two-parent fixture and the 64-parent batch alike: the CLI computes the route in float64 and stores float32 (the shed's four-layer sapiens stack measured 1.21e-05 in fp32 on this batch, past the gate, and this thirty-three-layer stack only adds rounding), and the wrapper's own route rerun in fp64 agrees with the same reference to float32 storage precision. `pll` lands within 0.05 of the true-residue column sums; matrix rows must exponentiate to 1 within 1e-4; the base encoder's residue-mean pooling reproduces `embed` within 1e-4; independent argmax infilling reproduces `fill` exactly; the strict load requires no missing, unexpected, or mismatched weights (tied storage aside); and the mean true-residue log-probability must beat the uniform baseline of -3.00, on the fixture and the batch both.
- The weights are brineylab's. The model card declares the **MIT license** in its frontmatter and ships no license file, so the MIT text at `/opt/model/LICENSE` is the producing codebase's (`brineylab/BALM-paper`, the repository the card links for its code); the base model, `facebook/esm2_t33_650M_UR50D`, is MIT as well. No credential is needed or stored.
