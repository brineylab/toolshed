---
name: antiberta2
description: "AntiBERTa2 antibody RoFormer language model: pseudo-log-likelihoods, per-sequence embeddings, masked infilling, and per-position amino-acid matrices for heavy/light pairs or a single chain. Reach for it to score, embed, or infill an antibody chain or pair, or to compute its per-position mutation profile."
metadata:
  version: 1.0.7
---
# antiberta2

Image: `ghcr.io/brineylab/toolshed/antiberta2:1.0.7`

AntiBERTa2 (`transformers`' RoFormer implementation), a 16-layer, 1024-dimensional antibody language model. Hugging Face `alchemab/antiberta2` revision `3123350a3ee741c02a5dcf5efc771f3fb588ae77` is in the image, and no network is needed. The caller supplies chains separately; the tool constructs a heavy-first paired representation with the model's `Ḣ`, `[SEP]` and `Ḷ` tokens. **The upstream training order is undocumented, and an explicit chain-order probe did not consistently prefer heavy-first; the paired layout is an unverified convention, not a validated reconstruction of training input.**

## Commands

```bash
antiberta2 pll --heavy h.fasta --light l.fasta --out pll.tsv
antiberta2 embed --heavy h.fasta --light l.fasta --out emb.npz
antiberta2 fill --heavy masked-h.fasta --light masked-l.fasta --out filled.fasta
antiberta2 matrix --heavy h.fasta --light l.fasta --out matrix.npz
```

Each takes `--device cuda` or `--device cpu`; the default is the GPU when one is visible.

## Inputs and outputs

- **In:** two FASTAs, heavy chains under `--heavy` and light chains under `--light`, matched by the first word of each id. Ids must be unique. Sequences contain the 20 standard amino acids; `fill` accepts `<mask>` at positions to infill. Paired input has five more special/marker positions than residues (`[CLS]`, `Ḣ`, `[SEP]`, `Ḷ`, final `[SEP]`); single-chain input has three (`[CLS]`, one chain marker, final `[SEP]`). Inputs longer than the initial 256-position table extend that frozen sinusoidal table deterministically: no donors are skipped and no residues are truncated. Longer rotary contexts are functional inference extensions, not sequences demonstrably used during AntiBERTa2 training.
- **`pll`:** TSV with header `id`, `pll`. Every residue in both chains is masked independently and its true residue's natural log-probability is summed. Normalize by pair length when comparing lengths.
- **`embed`:** `.npz` with `ids` and float32 `(n, 1024)` `embeddings`: the RoFormer's last hidden layer mean-pooled over all heavy and light residue positions, excluding specials and chain markers.
- **`fill`:** FASTA with one record per pair. Heavy and light sequences are joined by `|` for readable output; this is not the model input separator. Every `<mask>` is replaced by its highest-probability standard amino acid in one forward pass, while every unmasked residue remains unchanged.
- **`matrix`:** `.npz` with `ids`; `amino_acids`, the 20-element column order `ACDEFGHIKLMNPQRSTVWY`; and one float32 `(L, 20)` array per id. Each pair's residues are masked one at a time in batches of 32, with the other positions unchanged. Rows are natural log-probabilities over the 20 standard amino acids and run from heavy residue 1 through light residue end.

### Single-chain input

Supply a missing chain as an empty FASTA record carrying the pair's id, as with `ablang2`: `>id` followed by no sequence line. To score the fixture's heavy chain alone, write `empty-light.fasta` containing `>brii1` and run these full commands:

```bash
antiberta2 pll --heavy heavy.fasta --light empty-light.fasta --out heavy-pll.tsv
antiberta2 embed --heavy heavy.fasta --light empty-light.fasta --out heavy-emb.npz
antiberta2 fill --heavy masked-heavy.fasta --light empty-light.fasta --out heavy-filled.fasta
antiberta2 matrix --heavy heavy.fasta --light empty-light.fasta --out heavy-matrix.npz
```

For light-only input, put the light FASTA under `--light` and the corresponding empty record under `--heavy`. Strings in each FASTA are still matched by id; a record empty in both files or mismatched ids is refused. The single-chain representation has two fewer token positions than a pair with the same number of residues: `[CLS]`, one chain marker and the final `[SEP]`.

Heavy-only text supplied to the tokenizer is `Ḣ <heavy-residues>`, which becomes `[CLS] Ḣ … [SEP]`: it has no `Ḷ`, no second `[SEP]`, and no empty light slot. This is the layout of the model card's widget, `Ḣ Q V Q [MASK] E`, and example usage, `Ḣ Q V Q ... C A [MASK] D ... T V S S`. Light-only input is `[CLS] Ḷ … [SEP]`; this follows by symmetry from the heavy-only model-card form and is not documented upstream. In a light-only mean-PLL probe on the fixture's 107-residue light chain (natural log-probabilities normalized over the 20 standard residues), the `Ḷ`, `Ḣ`, and no-marker forms scored **−2.362514, −2.371142, and −2.353671**, respectively; the no-marker form scored highest on this single chain. These are observations, not a choice rule: the release fixes the `Ḷ` form by symmetry regardless of this one-chain comparison.

Each command treats only the supplied chain as residues. `pll` sums that chain's true-residue log-probabilities; `embed` pools only its residue positions; `fill` returns one FASTA sequence with no `|` separator; and `matrix` has one row per supplied residue in sequence order. Paired `fill` still returns `heavy|light`, and paired matrix rows still run heavy residues followed by light residues. Single-chain and paired PLLs are not directly comparable because they are scores of different model inputs, even when their lengths happen to match.

Barton et al., *Enhancing Antibody Language Models with Structural Information* (MLSB 2023), §2.2 states: "AntiBERTa2 can accept either unpaired (i.e. heavy chain only or light chain only) or paired antibody sequences, where chains are separated by a [SEP] token." Appendix A.1 reports "a dataset of 821.2 million unpaired antibodies" and "a total of 2.5 million paired antibodies". The paper does not specify the one-chain marker layout; the model card supplies the heavy-only examples quoted above.

## Compute

One NVIDIA GPU with driver 580 or newer (CUDA 13 image). The model is loaded in fp32 from its pinned safetensors checkpoint. Version 1.0.6 rebuilt the shared deterministic RoFormer sinusoidal positional table with the architecture's `create_weight()` before moving the model to GPU; 1.0.7 retains that behavior and extends the same deterministic formula beyond the initial 256 positions when needed. The checkpoint supplies no such table, so the wrapper does not rely on loader flags or incidental memory contents for the table's values. No learned parameter changes and the original 256 table values stay byte-identical. `pll` and `matrix` cost one forward pass per residue, in batches of 32 masked pair copies; `embed` and `fill` cost one forward pass per pair. Each command prints measured model-load and compute seconds, residue throughput, B200 GPU name, and peak GPU memory; the hardware test record contains those measurements.

## Running it

On a laptop, from the directory holding the FASTAs:

```bash
podman run --rm --device nvidia.com/gpu=all -v "$PWD":/work -w /work \
  ghcr.io/brineylab/toolshed/antiberta2:1.0.7 antiberta2 matrix --heavy h.fasta --light l.fasta --out matrix.npz
```

On a Slurm cluster with pyxis:

```bash
srun --gres=gpu:1 --container-image=ghcr.io#brineylab/toolshed/antiberta2:1.0.7 \
  --container-mounts="$PWD":/work --container-workdir=/work antiberta2 pll --heavy h.fasta --light l.fasta --out pll.tsv
```

## Gotchas

- **Paired membership is established, but chain order is unverified.** Barton et al., *Enhancing Antibody Language Models with Structural Information* (2023), §2.2 states that AntiBERTa2 accepts unpaired or paired sequences with chains separated by `[SEP]`; Appendix A.1 reports 2.5 million paired antibodies in the pre-training corpus. The tool sends `Ḣ <heavy-residues> [SEP] Ḷ <light-residues>` to `RoFormerTokenizer`, which adds `[CLS]` and final `[SEP]`, so the caller never writes separators. However, the upstream sources do not state which chain came first in training. A three-pair probe at the pinned revision compared actual `Ḣ heavy [SEP] Ḷ light` against actual `Ḷ light [SEP] Ḣ heavy`, including both swapped-marker alternatives. Mean PLL for heavy-first versus light-first was -1.3390 versus -1.3232, -1.2516 versus -1.2084, and -1.2016 versus -1.3421: light-first scored higher on two pairs and heavy-first on one. Marker-only probes cannot resolve this order. Therefore heavy-first is retained solely as this interface's deterministic convention and must not be cited as the training order or as an empirically validated preference. Pair-level results are not guaranteed to reproduce upstream's undocumented training layout.
- **Regression:** 1.0.5 could hit a CUDA RoFormer position-index error on in-limit pairs because its absent sinusoidal table was left uninitialized on GPU. This release rejects any parameter lacking the loader's initialized flag, deterministically rebuilds the frozen table before moving the model to GPU, and independently checks that the loaded table equals the architecture's sinusoidal construction. The added test scores a 251-residue pair and validates against an independent reference using the same explicitly verified initialization.
- Marker token ids at the pinned vocabulary are `Ḣ`=26, `Ḷ`=27, `[CLS]`=1, `[SEP]`=2 and `[MASK]`=3. AntiBERTa2's published `config.json` has `max_position_embeddings=256`, but its RoFormer embedding class explicitly supports arbitrary sequence lengths. Version 1.0.6's refusal above 251 residues blocked one real 253-residue donor pair; 1.0.7 grows only the non-learned sinusoidal table from its formula for the required token length, without changing the existing 256 rows. The new 253-residue pair exercises 258 tokens, two beyond the old table, and its long-context behavior is an explicit inference extrapolation.
- The 228-residue fixture is upstream's example heavy/light pair, 121 heavy + 107 light residues. The paired test crosses the wrapper's 32-mask batching threshold seven times, and the heavy-only and light-only tests cross it independently. The independent check masks one residue per forward pass rather than reusing the wrapper's encoder. An additional 251-residue pair confirms the former upper bound remains valid, and a 253-residue pair crosses the original 256-token positional-table boundary; all four commands are compared against independent RoFormer calls at 258 tokens using an explicitly constructed 258-row table with the original 256 rows unchanged.
- For each of paired, heavy-only and light-only input, `matrix` compares every log-probability against independent Transformers RoFormer calls; `pll` must equal its true-residue sum, `embed` must match independent last-layer pooling, and `fill` must exactly match independent argmax infilling. The heavy-only token ids are asserted exactly against the model card's form. Neither-chain and mismatched-id inputs are also tested as refusals. The weight load requires `missing_keys=[]` and `mismatched_keys=[]`.
- Weights and source carry Alchemab's **AntiBERTa2 License**, which permits non-commercial research and academic use and redistribution with attribution, license inclusion and the required runtime notice. The upstream `LICENSE` is shipped beside the weights as `/opt/model/LICENSE`, and every invocation prints the notice to stderr. Commercial use is not permitted by this license; no credential is needed or stored.
