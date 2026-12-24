---
name: rde-ppi
description: "Protein-protein and antibody-antigen binding ddG prediction using luost26/RDE-PPI (Rotamer Density Estimator + 3-fold SKEMPI ensemble)."
metadata:
  version: 1.0.0
---
# rde-ppi

Image: `ghcr.io/brineylab/toolshed/rde-ppi:1.0.0`

Containerized CLI wrapper for `luost26/RDE-PPI` (commit `58887deb851bd0903295671002693e180c2d51fb`) bundling both official checkpoints (`DDG_RDE_Network_30k.pt` and pretrained `RDE.pt`) on PyTorch 2.14.1 CUDA 13 and BioPython. Weights, source, and Apache-2.0 license live inside `/opt/model` and `/opt/rde-ppi`; runs require no network.

## Commands

Score single or multi-point protein–protein / antibody–antigen interface mutations:

```bash
rde-ppi score /toolshed/test/1BRS_AD.pdb \
  --mutations /toolshed/test/mutations.tsv \
  -o /tmp/rde_ppi_scores.tsv

rde-ppi score /toolshed/test/1BRS_AD.cif \
  --mutations "A:K25A;D:Y29A;A:K25A,D:Y29A" \
  -o /tmp/rde_ppi_inline.tsv
```

## Inputs and outputs

- **In:** First-model `.pdb`, `.cif`, or `.mmcif` complex structure (`MSE` normalized to `MET`; alternate conformations beyond the primary conformer deduplicated). Optionally restrict retained chains with `--chains A,D`.
- **`--mutations`:** TSV file (headered `mutation` / `mutations` column or unheadered `id\tmutation` lines) or semicolon-separated inline specifications (`CHAIN:WT+POS+MUT`, comma-joined for native multi-point evaluation, supporting PDB insertion codes such as `H:T52AA`). Add `--allow-wt-mismatch` if structure WT differs from the mutation table.
- **Output TSV:** `id`, `mutation`, `num_mutations`, `ddg_kcal_mol`, `ddg_std`, `fold0`, `fold1`, `fold2`.
  - Sign convention: `ddg_kcal_mol` is the 3-fold CV ensemble mean of `dG_mut - dG_wt` (kcal/mol): positive indicates destabilized/weaker binding, negative indicates stabilized/stronger binding.

## Compute

One GPU (`--device auto`, falling back cleanly to CPU when CUDA is unavailable; force with `--device cuda` or `--device cpu`). Each variant crops to the `128` nearest residues around mutated positions via `SelectedRegionFixedSizePatch`, so runtime scales linearly with variant count (`--batch-size 32` default) rather than full-complex size.

## Running it

```bash
podman run --rm --network none --device nvidia.com/gpu=all -v "$PWD":/work -w /work \
  ghcr.io/brineylab/toolshed/rde-ppi:1.0.0 \
  rde-ppi score /work/complex.pdb --mutations /work/mutations.tsv -o /work/rde_ppi.tsv
```

## Gotchas

- `RDE-PPI` uses wild-type rotamer chi angles (masked at mutated positions `mut_flag=True`) plus backbone geometry (`backbone+CB` at `128`-residue interface patches); extreme mutations requiring large backbone rearrangements are not repacked.
- Standard 20 canonical amino acids only; heteroatom ligands and glycans are ignored during BioPython residue extraction.
- Test scope: 195-residue barnase–barstar crystal structure `test/1BRS_AD.pdb` and `test/1BRS_AD.cif` (chains `A` and `D`), verifying single and multi-point mutations and PDB vs mmCIF agreement.
- Licensing: `luost26/RDE-PPI` and its checkpoints are licensed under the **Apache License 2.0** (`/opt/model/LICENSE`).
