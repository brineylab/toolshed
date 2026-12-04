---
name: balm-moe
description: "BALM-MoE sparse mixture-of-experts antibody language model: pseudo-log-likelihoods, per-sequence embeddings, masked infilling, and per-position amino-acid matrices for antibody chains. Reach for it to score, embed, or infill an individual antibody chain, or to compute its per-position mutation profile."
metadata:
  version: 1.0.0
---
# balm-moe

Image: `ghcr.io/brineylab/toolshed/balm-moe:1.0.0`

BALM-MoE (the BALM package's sparse mixture-of-experts implementation), a 30-layer, 640-dimensional antibody language model with eight experts and top-2 routing (200M active parameters per its card), pre-trained on a mixture of paired and unpaired antibody sequences. Hugging Face `brineylab/BALM-MoE` revision `51842e69ca3f0ae3f239d5fbd854c78bc0857f82` is in the image as safetensors, with the architecture and tokenizer from `github.com/brineylab/BALM` at commit `a91d7b4fb44e32eec011637482aad392fe3be7ef` installed in the image -- the load the model card itself documents -- so no network is needed. Each input is one antibody chain.

## Commands

```bash
balm-moe pll --in sequences.fasta --out pll.tsv
balm-moe embed --in sequences.fasta --out emb.npz
balm-moe fill --in masked.fasta --out filled.fasta
balm-moe matrix --in sequences.fasta --out matrix.npz
```

Each takes `--device cuda` or `--device cpu`; the default is the GPU when one is visible.

## Inputs and outputs

- **In:** a FASTA of single chains under `--in`, in the protein tools' convention. The first word of each header is its id; ids must be unique. Sequences contain the 20 standard amino acids; `fill` accepts `<mask>` at positions to infill. A chain has at most **254 residues**: rotary positions do not read the position-embedding table, but the training length stands: a chain of L residues with its `<cls>` and `<eos>` spans L+2 of the 256 positions the model was trained on.
- **`pll`:** TSV with header `id`, `pll`. Every residue is masked independently and the true residue's natural log-probability is summed. Divide by chain length when comparing lengths.
- **`embed`:** `.npz` with `ids` in input order and float32 `(n, 640)` `embeddings`: the base encoder's last hidden layer mean-pooled over all residue positions, excluding the special tokens.
- **`fill`:** FASTA with one completed sequence per input id. Every `<mask>` is independently replaced by its highest-probability standard amino acid in one forward pass, while every unmasked residue remains unchanged.
- **`matrix`:** `.npz` with `ids`; `amino_acids`, the 20-element column order `ACDEFGHIKLMNPQRSTVWY`; and one float32 `(L, 20)` array per id. Every residue is masked independently, one residue per forward pass, with all other positions unmodified. The entries are natural log-probabilities of the 20 standard amino acids at that position: the full-vocabulary masked-LM distribution restricted to the 20 standard-amino-acid columns and renormalized over them, so each row exponentiates to probability 1 and whatever probability the vocabulary assigns to its non-amino-acid tokens is discarded (the test's record reports that off-vocabulary mass). Rows are in input order, one per residue, with no separator row.

## Compute

One NVIDIA GPU with driver 580 or newer (CUDA 13 image). The 2.9 GB safetensors checkpoint is loaded in fp32 (about 1.25 s); `pll` and `matrix` then run the model in float64 — the shed's four-layer sapiens stack measured max |dp| 1.21e-05 in fp32 against an unbatched float64 reference on the real 64-parent FLAIRR batch, past the 1e-5 gate this matrix is held to, and this thirty-layer stack only adds rounding — and store float32, while `embed` and `fill` stay in fp32. `pll` and `matrix` cost one masked forward pass per residue, one residue at a time (see Gotchas for why they never batch): about 12.9 residues/s on an A100, the most expensive matrix of the campaign's antibody models — a 64-parent FLAIRR batch of 7,828 residues takes about ten minutes. `embed` and `fill` cost one forward pass per sequence; peak GPU memory is about 5.8 GiB. Each command prints measured model-load and compute seconds, residue throughput, GPU name and peak GPU memory; `results/balm-moe/1.0.0.txt` contains the hardware measurements.

## Running it

On a laptop, from the directory holding the FASTAs (drop `--device` without a GPU):

```bash
podman run --rm --device nvidia.com/gpu=all -v "$PWD":/work -w /work \
  ghcr.io/brineylab/toolshed/balm-moe:1.0.0 balm-moe matrix --in sequences.fasta --out matrix.npz
```

On a Slurm cluster with pyxis:

```bash
srun --gres=gpu:1 --container-image=ghcr.io#brineylab/toolshed/balm-moe:1.0.0 \
  --container-mounts="$PWD":/work --container-workdir=/work balm-moe pll --in sequences.fasta --out pll.tsv
```

## Gotchas

- **Single-chain input is the model's own unpaired form.** The model card: "BALM-MoE is a sparse mixture-of-experts antibody language model pre-trained on a mixture of paired and unpaired antibody sequences", and the MoE paper's own evaluation scores the unpaired share of that mixture as bare single chains (`chain_columns=["sequence"]`, `antibody_datatype="unpaired"`) through BalmTokenizer, which wraps each in `<cls>` and `<eos>` itself. A lone chain gets no invented partner and no chain-pair separator. The 32-token vocabulary is balm's own.
- **The architecture is not in `transformers`.** The model card's own Use form loads `BalmMoEForMaskedLM` and `BalmTokenizer` from the BALM package, which the image installs from `github.com/brineylab/BALM` at the pinned commit (its trainer needs `datasets`, `accelerate` and `wandb` at import time; the image carries them).
- **The released attention dropout is stochastic at eval time; the tool gates it.** balm a91d7b4's `SelfAttention` passes `dropout_p=self.attn_dropout` (0.1, the config's `attention_dropout`) straight to `F.scaled_dot_product_attention` with no training-mode gate, while the same layers' `nn.Dropout` modules do honor `.eval()` — so the released path recomputes differently on every forward (measured: run-to-run max |dp| 1.88 on a 126-residue parent in fp32, and 4.09 from the ungated fp64 path against the gated one), and a stochastic route could never sit under the 1e-5 gate. The wrapper sets every `SelfAttention`'s `attn_dropout` to 0.0 after `.eval()`, restoring the eval semantics the module's own dropout layers already have; the gated path is bitwise stable run to run, in fp32 and fp64 both, and the weights are untouched. The test asserts the released value is 0.1 in all 30 layers before applying the same gate.
- **`matrix` and `pll` never batch masked copies.** The sparse layers' expert capacity is `int(1.0 * batch_tokens / 8)`, and over-capacity top-2 assignments are dropped (passed through the residual), so which assignments survive depends on the batch shape: a batched-32 pass disagrees with the single-mask pass by 0.15 on the same masked row and 1.52 across a whole 126-residue matrix. The route therefore masks one residue per forward at batch shape 1 — the same shape the fp64 reference holds it to. About half of each sparse layer's assignments are dropped at any batch shape (~50.6% measured at B=1 and B=32): that is the released architecture at capacity 1.0, unchanged by the tool.
- The test's fixtures are two FLAIRR heavy-chain parents, 119 and 121 residues, and the real 64-parent FLAIRR batch (7,828 residues, lengths 115..127), which the same `matrix` command must also serve. `fill` masks five conserved framework positions of the 119-residue parent (the N-terminal valine, the invariant cysteine, the two conserved tryptophans, and the C-terminal serine) and requires at most two of the five to differ from the parent. An independent unbatched fp64 reference — one masked forward per residue, full-vocabulary log-softmax renormalized over the 20 columns, under the same dropout gate — reproduces `matrix` within 1e-5: on the fixture, the CLI's float32 npz (its route computes in float64) and the wrapper's own route rerun in fp64 both; on the batch, the CLI's npz against the same reference (two full passes of the batch fit the test's half hour; the wrapper's route is the unbatched fp64 shape itself, so the fixture's rerun already prices it). `pll` lands within 0.05 of the true-residue column sums; matrix rows must exponentiate to 1 within 1e-4; the base encoder's residue-mean pooling reproduces `embed` within 1e-4; independent argmax infilling reproduces `fill` exactly; the strict load requires no missing, unexpected, or mismatched weights (tied storage aside); and the mean true-residue log-probability must beat the uniform baseline of -3.00, on the fixture and the batch both.
- The weights and the BALM package are brineylab's, published under the **MIT license**. The model card declares MIT in its frontmatter, ships no license file, and links `github.com/brineylab/MoE-paper` as its code, so the MIT text at `/opt/model/LICENSE` is that repository's; the BALM package's MIT license ships with the package in the image. No credential is needed or stored.
