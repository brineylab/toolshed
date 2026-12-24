---
name: thermompnn
description: "Protein stability ddG prediction from 3D structure using Kuhlman-Lab/ThermoMPNN (ProteinMPNN backbone encoder + LightAttention transfer head)."
metadata:
  version: 1.0.0
---
# thermompnn

Image: `ghcr.io/brineylab/toolshed/thermompnn:1.0.0`

Containerized CLI wrapper for `Kuhlman-Lab/ThermoMPNN` (commit `370f76ec62bd929f7425e311d8df04a0d094990f`, `thermoMPNN_default.pt` + ProteinMPNN `v_48_020.pt`) on PyTorch 2.14.1 CUDA 13, OmegaConf, and BioPython. All weights and MIT license are bundled inside `/opt/model` and `/opt/thermompnn`; inference runs completely offline.

## Commands

Score specific single/multi-point variants or run a full site-saturation mutagenesis (SSM) scan in complex context:

```bash
thermompnn score /toolshed/test/1BRS_AD.pdb \
  --mutations /toolshed/test/mutations.tsv \
  --chains A,D -o /tmp/thermompnn_scores.tsv

thermompnn score /toolshed/test/1BRS_AD.cif \
  --mutations "A:K25A;D:Y29A;A:K25A,D:Y29A" \
  -o /tmp/thermompnn_cif.tsv

thermompnn ssm /toolshed/test/1BRS_AD.pdb \
  --chain A --chains A,D -o /tmp/thermompnn_ssm.tsv
```

## Inputs and outputs

- **In:** First-model `.pdb`, `.cif`, or `.mmcif` structure. `--chains` selects comma-separated protein chains included in the ProteinMPNN graph (default: all standard protein chains). Insertion codes (e.g. `H:T52AA`) and non-contiguous author numbering are mapped cleanly to contiguous backbone coordinates without inserting coordinate gaps.
- **`--mutations` (`score`):** TSV file (headered `mutation` / `mutations` or `id\tmutation` lines) or semicolon-separated `CHAIN:WT+POS+MUT` specs (comma-joined for multi-point variants). Use `--allow-wt-mismatch` to score substitutions even if the input WT differs from the crystal structure residue.
- **`score` output TSV:** `id`, `mutation`, `num_mutations`, `ddg_kcal_mol`.
  - Sign convention: positive `ddg_kcal_mol` indicates destabilization (higher ΔG / unfavorable folding mutation), negative indicates stabilization, matching ThermoMPNN's MegaScale sign convention (`-ddG_ML`).
- **`ssm` output TSV:** `chain`, `position`, `wildtype`, `mutation`, `variant`, `ddg_kcal_mol` (across all 19 non-WT amino acids by default, or 20 with `--include-wt`).

## Compute

One GPU (`--device auto`, falling back to CPU cleanly when CUDA is absent; force with `--device cuda` or `--device cpu`). Checkpoint size is ~45 MB combined; a single forward pass computes backbone embeddings for the entire complex and evaluates thousands of mutations in under a second.

## Running it

```bash
podman run --rm --network none --device nvidia.com/gpu=all -v "$PWD":/work -w /work \
  ghcr.io/brineylab/toolshed/thermompnn:1.0.0 \
  thermompnn score /work/complex.pdb --mutations /work/mutations.tsv -o /work/thermompnn.tsv
```

## Gotchas

- ThermoMPNN was trained on **monomeric folding stability** (MegaScale cDNA proteolysis ΔΔG) rather than binding ΔΔG directly, though complex partner chains passed via `--chains` provide structural packing context at the interface.
- Multi-point variants (`num_mutations > 1`) are scored as the additive sum of constituent single-site predictions from the shared wild-type backbone.
- Non-protein HETATMs and alternate conformations beyond the primary conformer are stripped prior to ProteinMPNN featurization; `MSE` is normalized to `MET`.
- Test scope: 195-residue barnase–barstar crystal structure `test/1BRS_AD.pdb` and `test/1BRS_AD.cif` (chains `A` and `D`), verifying single/multi-mutant scoring, PDB vs mmCIF agreement, and full chain-`A` SSM scanning.
- Licensing: `Kuhlman-Lab/ThermoMPNN` is licensed under the **MIT License** (`/opt/model/LICENSE`).
