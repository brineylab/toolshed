---
name: stab-ddg
description: "StaB-ddG binding free-energy change (ddG) predictor for single and multi-point mutations at protein-protein and antibody-antigen interfaces, with both zero-shot MegaScale stability transfer (`stability`, `proteinmpnn`) and SKEMPI-tuned (`stabddg`) weights. Reach for it when scoring interface mutational effects or comparing physics protocols against inverse-folding ddG predictors."
metadata:
  version: 1.0.0
---
# stab-ddg

Image: `ghcr.io/brineylab/toolshed/stab-ddg:1.0.0`

StaB-ddG (`LDeng0205/StaB-ddG` at commit `b19a5d72637a6b581b16f38af39383658e5ae1a5`), on PyTorch 2.14.1 CUDA 13, BioPython 1.85, NumPy 2.2.6, and SciPy 1.15.3. StaB-ddG parameterizes binding free-energy changes via thermodynamic transfer ($\Delta\Delta G_{\text{bind}} = \Delta\Delta G_{\text{fold}}^{\text{complex}} - \Delta\Delta G_{\text{fold}}^{A} - \Delta\Delta G_{\text{fold}}^{B}$) over ProteinMPNN backbones. All three upstream checkpoints (`stabddg`, `stability`, `proteinmpnn`) and the MIT license are baked into `/opt/model/`; runs need no network.

## Commands

Score one or more single- or multi-point variants inline using colon syntax (`CHAIN:WT<pos>MUT`) or SKEMPI syntax (`WT<chain><pos>MUT`):

```bash
stab-ddg score --structure complex.pdb --chains-a H L --chains-b A --mutations H:Y32A H:Y32A,L:S91A --out scores.tsv
stab-ddg score --structure complex.cif --chains-a A --chains-b D --mutations KA25A HA100A,DD39A --model stability --out stability_zeroshot.tsv
```

Score a batch of variants from a CSV or TSV file (`id`/`entry_id` and `mutations` columns) in a single model load:

```bash
stab-ddg score --structure complex.cif --chains-a H L --chains-b A --mutations-file variants.tsv --out batch_scores.tsv --ensemble 20 --seed 0
```

Supported `--model` checkpoints in `/opt/model/`: `stabddg` (default; sequentially fine-tuned on MegaScale stability + SKEMPI v2.0), `stability` (`stability_finetuned.pt`, MegaScale-only zero-shot on binding interfaces), and `proteinmpnn` (`proteinmpnn.pt`, raw inverse-folding checkpoint). `--device` defaults to `cuda` when available, else `cpu`.

## Inputs and outputs

- **In (`--structure`):** model-1 `.pdb`, `.cif`, or `.mmcif`. Chains use **author** chain identifiers (`auth_asym_id` for mmCIF) and author residue numbering (including negative indices or insertion codes like `100A`). Standard protein N/CA/C/O backbone atoms (including selenomethionine `MSE` mapped to `M`) are retained; waters, glycans, small-molecule ligands, and alternate locations other than the first are ignored.
- **In (`--chains-a`, `--chains-b`):** non-overlapping lists of chains forming binding partners A and B (whitespace- or comma-separated).
- **In (`--mutations` / `--mutations-file`):** single-point tokens (`H:Y32A`, `H:Y100FA`, or SKEMPI `YH32A`) and comma-separated multi-point variants (`H:Y32A,L:S91A`). Mutation wild-type letters are checked strictly against the parsed crystal coordinates. `--mutations-file` reads TSV or CSV files carrying a `mutations` (or `Mutation`, `Mutation(s)_cleaned`, `Mutation(s)_PDB`) column and optional `id` (`entry_id`, `name`) column.
- **Out (`--out`):** tab-delimited TSV with columns `id`, `complex`, `mutations`, `ddg_pred`, `model`. Predictions follow standard binding $\Delta\Delta G$ sign convention (**negative is stabilizing / tighter binding, positive is destabilizing / weaker binding**).

## Compute

One GPU, ~20 MB of checkpoint weights across the three bundled `.pt` files, lightweight VRAM (< 2 GB for typical Fab–antigen complexes) and ~0.1–0.3 s per batch of interface mutations with `--ensemble 20` on modern NVIDIA GPUs. Checkpoints load once per invocation, so prefer `--mutations-file` over spawning a fresh process per variant. Short complexes also run cleanly on CPU (`--device cpu`) in seconds.

## Running it

```bash
podman run --rm --device nvidia.com/gpu=all -v "$PWD":/work -w /work ghcr.io/brineylab/toolshed/stab-ddg:1.0.0 \
  stab-ddg score --structure complex.cif --chains-a H L --chains-b A --mutations-file variants.tsv --out scores.tsv
```

```bash
srun --gres=gpu:1 --container-image=ghcr.io#brineylab/toolshed/stab-ddg:1.0.0 --container-mounts="$PWD":/work --container-workdir=/work \
  stab-ddg score --structure complex.cif --chains-a H L --chains-b A --mutations-file variants.tsv --out scores.tsv
```

Add `--network none` for offline podman verification.

## Gotchas

- **Weights & license:** Code and all three checkpoints (`stabddg.pt`, `stability_finetuned.pt`, `proteinmpnn.pt`) come from `LDeng0205/StaB-ddG` under the **MIT License** (`/opt/model/LICENSE`).
- **SKEMPI leakage boundary:** Default `--model stabddg` was fine-tuned on SKEMPI v2.0 (alongside MegaScale). For zero-shot or SKEMPI-parity comparisons where SKEMPI training labels must not leak, pass `--model stability` or `--model proteinmpnn` (zero binding labels seen) or evaluate `stabddg` strictly out-of-distribution on non-SKEMPI complexes.
- **Fixture & kNN graph threshold:** Upstream ProteinMPNN uses `k_neighbors=48` on backbone CA atoms; the test suite runs on the 195-residue barnase–barstar crystal complex (`1BRS`, chains `A`+`D`) in both `.pdb` and `.cif` forms, exercising full 48-neighbor structural context, single- and double-point mutations, author residue indexing, and all three baked checkpoints.
- **Backbone only:** StaB-ddG models protein N/CA/C/O atoms only and ignores glycans, ions, and small-molecule haptens.
