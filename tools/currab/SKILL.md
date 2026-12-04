---
name: currab
description: "CurrAb antibody language model: pseudo-log-likelihoods, per-sequence embeddings, masked infilling, and per-position amino-acid matrices for unpaired antibody heavy chains. Reach for it to score, embed, or infill an individual heavy chain, or to compute its per-position mutation profile."
metadata:
  version: 1.0.0
---
# currab

Image: `ghcr.io/brineylab/toolshed/currab:1.0.0`

CurrAb (`transformers`' ESM-2 implementation), a 33-layer, 1280-dimensional antibody language model pre-trained on OAS paired and unpaired sequences with the curriculum learning approach of the CurrAb paper. Hugging Face `brineylab/CurrAb` revision `92e28534663e163f1b398f773b3fe041085737d9` is in the image as safetensors, and no network is needed. Each input is one antibody heavy chain, in the model card's unpaired-heavy form.

## Commands

```bash
currab pll --in sequences.fasta --out pll.tsv
currab embed --in sequences.fasta --out emb.npz
currab fill --in masked.fasta --out filled.fasta
currab matrix --in sequences.fasta --out matrix.npz
```

Each takes `--device cuda` or `--device cpu`; the default is the GPU when one is visible.

## Inputs and outputs

- **In:** a FASTA of single heavy chains under `--in`, in the protein tools' convention. The first word of each header is its id; ids must be unique. Sequences contain the 20 standard amino acids; `fill` accepts `<mask>` at positions to infill. A chain has at most **319 residues**: the unpaired-heavy form spends `<cls>` + L residues + a trailing `<cls>` + `<eos>` = L+3 of the 322 position embeddings.
- **`pll`:** TSV with header `id`, `pll`. Every residue is masked independently and the true residue's natural log-probability is summed. Divide by chain length when comparing lengths.
- **`embed`:** `.npz` with `ids` in input order and float32 `(n, 1280)` `embeddings`: the base encoder's last hidden layer mean-pooled over all residue positions, excluding the special tokens.
- **`fill`:** FASTA with one completed sequence per input id. Every `<mask>` is independently replaced by its highest-probability standard amino acid in one forward pass, while every unmasked residue remains unchanged.
- **`matrix`:** `.npz` with `ids`; `amino_acids`, the 20-element column order `ACDEFGHIKLMNPQRSTVWY`; and one float32 `(L, 20)` array per id. Every residue is masked independently in batches of 32, with all other positions unmodified. The entries are natural log-probabilities of the 20 standard amino acids at that position: the full-vocabulary masked-LM distribution restricted to the 20 standard-amino-acid columns and renormalized over them, so each row exponentiates to probability 1 and whatever probability the vocabulary assigns to its non-amino-acid tokens is discarded (the test's record reports that off-vocabulary mass). Rows are in input order, one per residue, with no separator row.

## Compute

One NVIDIA GPU with driver 580 or newer (CUDA 13 image). The 2.6 GB safetensors checkpoint is loaded in fp32; `pll` and `matrix` then run the model in float64 — the shed's four-layer sapiens stack measured max |dp| 1.21e-05 in fp32 against an unbatched float64 reference on the real 64-parent FLAIRR batch, past the 1e-5 gate this matrix is held to, and this thirty-three-layer stack only adds rounding — and store float32, while `embed` and `fill` stay in fp32. `pll` and `matrix` cost one forward pass per residue, in batches of 32 masked sequence copies; `embed` and `fill` cost one forward pass per sequence. Each command prints measured model-load and compute seconds, residue throughput, GPU name and peak GPU memory; `results/currab/1.0.0.txt` contains the hardware measurements.

## Running it

On a laptop, from the directory holding the FASTAs (drop `--device` without a GPU):

```bash
podman run --rm --device nvidia.com/gpu=all -v "$PWD":/work -w /work \
  ghcr.io/brineylab/toolshed/currab:1.0.0 currab matrix --in sequences.fasta --out matrix.npz
```

On a Slurm cluster with pyxis:

```bash
srun --gres=gpu:1 --container-image=ghcr.io#brineylab/toolshed/currab:1.0.0 \
  --container-mounts="$PWD":/work --container-workdir=/work currab pll --in sequences.fasta --out pll.tsv
```

## Gotchas

- **Single-chain input is directly evidenced, per chain type.** The model card: "The tokenizer expects inputs in the format: [\"VQ..SS\<cls>EV..IK\"] for paired sequences, [\"VQ..SS\<cls>\"] for unpaired heavy chains and [\"\<cls>EV..IK\"] for unpaired light chains." A FASTA record carries no chain type, so this tool implements one of the two documented unpaired forms — the unpaired-**heavy** form, the bare residues with a trailing `<cls>` token, wrapped by the tokenizer's own `<cls>`/`<eos>` — and takes heavy chains; the corpora it serves are heavy chains. The unpaired-light form is the same separator moved to the front. The 33-token vocabulary is ESM-2's with `<sep>` in place of `<null_1>`; no chain-pair separator exists.
- The test's fixtures are two FLAIRR heavy-chain parents, 119 and 121 residues — each crosses the wrapper's 32-mask batching threshold four times — and the real 64-parent FLAIRR batch (7,828 residues, lengths 115..127), which the same `matrix` command must also serve. `fill` masks five conserved framework positions of the 119-residue parent (the N-terminal valine, the invariant cysteine, the two conserved tryptophans, and the C-terminal serine) and requires at most two of the five to differ from the parent. An independent unbatched fp64 reference — one masked forward per residue, full-vocabulary log-softmax renormalized over the 20 columns — reproduces `matrix` within 1e-5 on the two-parent fixture and the 64-parent batch alike: the CLI computes the route in float64 and stores float32 (the shed's four-layer sapiens stack measured 1.21e-05 in fp32 on this batch, past the gate, and this thirty-three-layer stack only adds rounding), and the wrapper's own route rerun in fp64 agrees with the same reference to float32 storage precision. `pll` lands within 0.05 of the true-residue column sums; matrix rows must exponentiate to 1 within 1e-4; the base encoder's residue-mean pooling reproduces `embed` within 1e-4; independent argmax infilling reproduces `fill` exactly; the strict load requires no missing, unexpected, or mismatched weights (tied storage aside); and the mean true-residue log-probability must beat the uniform baseline of -3.00, on the fixture and the batch both.
- The weights are brineylab's, published under the **MIT license** (the curriculum-paper repository's). The license ships beside the weights as `/opt/model/LICENSE`; no credential is needed or stored.
