---
name: dsmbind
description: "Unsupervised SE(3) denoising score matching binding energy predictor using wengong-jin/DSMBind with bundled ESM-2 3B backbone embeddings."
metadata:
  version: 1.0.0
---
# dsmbind

Image: `ghcr.io/brineylab/toolshed/dsmbind:1.0.0`

Containerized CLI wrapper for `wengong-jin/DSMBind` (commit `66a3877b758b7ede9eb60110ee2be530345563d2`, `AllAtomEnergyModel` checkpoints `model.skempi.allatom` and `model.antibody.allatom`), bundling pure-PyTorch `SRU++` (`3.0.0-dev`) and `facebook/esm2_t36_3B_UR50D` (revision `476b6399`) layer-36 embeddings across 86 verified 128 MiB chunks. All weights, upstream code, and licenses (DSMBind MIT, ESM-2 MIT, SRU MIT) live inside `/opt/model` and `/opt/esm2-3b`; runs require no network.

## Commands

Score an intact protein–protein or antibody–antigen interface, or compare wild-type vs mutated interface variants:

```bash
dsmbind score /toolshed/test/1BRS_AD.pdb \
  --model skempi --binder A --target D \
  --mutations /toolshed/test/mutations_skempi.tsv \
  -o /tmp/dsmbind_skempi.tsv

dsmbind score /toolshed/test/antibody.pdb \
  --model antibody --binder H,L --target P \
  --mutations /toolshed/test/mutations_ab.tsv \
  -o /tmp/dsmbind_ab.tsv

dsmbind score /toolshed/test/1BRS_AD.cif \
  --model skempi --binder A --target D \
  -o /tmp/dsmbind_complex.tsv
```

## Inputs and outputs

- **In:** First-model `.pdb`, `.cif`, or `.mmcif` complex structure. Specify comma-separated `--binder` and `--target` chain IDs (omitted only when a structure has exactly two protein chains). Select `--model skempi` (general PPI) or `--model antibody` (Ab–Ag).
- **`--mutations`:** Optional TSV file (headered `mutation`/`mutations` or `id\tmutation` lines) or semicolon-separated `CHAIN:WT+POS+MUT` variants (comma-joined for multi-point mutations, supporting PDB insertion codes).
- **Complex-only output TSV (no `--mutations`):** `structure`, `model`, `binder_chains`, `target_chains`, `score`, `neg_score`.
- **Mutation output TSV (`--mutations`):** `id`, `mutation`, `num_mutations`, `wt_score`, `mut_score`, `delta_score`, `ddg_proxy`.
  - Sign convention: DSMBind's raw predicted energy `score` is **higher = stronger binding**; `delta_score = mut_score - wt_score` (positive = stronger binding), while `ddg_proxy = wt_score - mut_score` aligns with physical ΔΔG (negative = stronger binding / stabilizing).

## Compute

One GPU (`>= 16 GB` VRAM recommended, e.g. L4/A100/B200) because the bundled `esm2_t36_3B_UR50D` encoder runs in `float32` (`~11.4 GB` weights, assembled into `/tmp` once per run and SHA-256 verified before loading). First shard assembly takes ~15–20 seconds; chain embeddings are cached in memory across variants. CPU execution is supported via `--device cpu` but slow for 3B embeddings.

## Running it

```bash
podman run --rm --network none --device nvidia.com/gpu=all -v "$PWD":/work -w /work \
  ghcr.io/brineylab/toolshed/dsmbind:1.0.0 \
  dsmbind score /work/complex.pdb --model antibody --binder H,L --target A --mutations /work/mutations.tsv -o /work/dsmbind.tsv
```

## Gotchas

- Individual chains are limited to `1022` residues by ESM-2 3B positional limits; interface cropping takes the nearest `--patch-size` (`50` by default) residues per partner.
- When scoring in-silico `--mutations` without supplying repacked mutant structures, ESM-2 3B sequence embeddings and 14-atom sidechain type indices are recomputed while preserving shared `N, CA, C, O, CB` coordinates (distal mutated sidechain atoms beyond shared names are zero-masked by DSMBind's atom mask).
- Upstream compatibility patches applied inside `/opt/dsmbind` and `/opt/sru`: replaced deprecated `torch.symeig` with `torch.linalg.eigh(UPLO='U')`, registered frame/eye buffers cleanly instead of hardcoded `.cuda()`, removed unused `drug`/`rdkit`/`chemprop` top-level imports, and replaced runtime C++/CUDA JIT compilation in `sru` with pure-PyTorch recurrence using `.unbind(0)`.
- Test scope: 195-residue barnase–barstar `test/1BRS_AD.pdb` and `test/1BRS_AD.cif` (`model.skempi.allatom`), plus 520-residue antibody–antigen `test/antibody.pdb` (`model.antibody.allatom`).
- Licensing: `wengong-jin/DSMBind` (`/opt/model/LICENSE`), Meta `esm2_t36_3B_UR50D` (`/opt/model/LICENSE-ESM`), and `asappresearch/sru` (`/opt/model/LICENSE-SRU`) are distributed under the **MIT License**.
