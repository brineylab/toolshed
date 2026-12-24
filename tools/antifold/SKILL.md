---
name: antifold
description: "Antibody inverse-folding log-probabilities and mutation scoring using oxpig/AntiFold on heavy/light chains and optional antigen context."
metadata:
  version: 1.0.0
---
# antifold

Image: `ghcr.io/brineylab/toolshed/antifold:1.0.0`

Containerized CLI wrapper for `oxpig/AntiFold` (commit `9918344067f34a6b026f2634fdba212fc3e6e986`, weights `v1`) on PyTorch 2.14.1 CUDA 13, PyG, ANARCII `2.0.8`, BioPython, and biotite. The weights, ANARCII models, upstream source, and BSD-3-Clause license are in the image; inference runs offline with no Hugging Face cache or token.

## Commands

Score antibody/antigen mutations or compute per-residue natural-log probabilities from PDB or mmCIF structures:

```bash
antifold score /toolshed/test/antibody.pdb \
  --mutations /toolshed/test/mutations.tsv \
  --heavy H --light L --antigen P \
  -o /tmp/antifold_scores.tsv

antifold score /toolshed/test/antibody.cif \
  --mutations "H:Y27A;H:Y27A,L:S26A" \
  -o /tmp/antifold_auto.tsv

antifold logprobs /toolshed/test/antibody.pdb \
  --heavy H --light L --antigen P \
  -o /tmp/antifold_logprobs.tsv
```

## Inputs and outputs

- **In:** First-model PDB or `.cif`/`.mmcif` structure. Specify `--heavy`, optional `--light`, optional `--antigen` (comma-separated antigen chain IDs included as 3D backbone context via `custom_chain_mode=True`), or `--nanobody` for VHH / single-chain heavy structures. If `--heavy` is omitted, bundled ANARCII auto-detects heavy, kappa/lambda light, and remaining protein antigen chains offline.
- **`--mutations` (`score`):** TSV file (with `mutation`/`mutations` header column or unheadered `id\tmutation` / `mutation` lines) or semicolon-separated inline mutation specs (`CHAIN:WT+POS+MUT`, comma-joined for multi-point variants, supporting insertion codes such as `H:T52AA`). Add `--allow-wt-mismatch` to score when PDB WT differs from the requested WT residue.
- **`score` output TSV:** `id`, `mutation`, `num_mutations`, `log_odds`, `ddg_proxy`, `wt_logp`, `mut_logp`, `mean_perplexity`, `assumed_region`.
  - Sign convention: `log_odds = sum(log P(mut) - log P(wt))` (higher is more favorable); `ddg_proxy = -log_odds` aligns with physical ΔΔG (negative = more favorable/stabilizing).
- **`logprobs` output TSV:** `pdb_posins`, `pdb_chain`, `pdb_res`, `top_res`, `pdb_pos`, `perplexity`, `assumed_region`, plus natural-log probabilities for all 20 canonical amino acids `A`..`Y`.

## Compute

One GPU (`--device auto`, falling back to CPU when CUDA is unavailable; use `--device cuda` or `--device cpu` to force). Weight loading is ~567 MB (`model.pt`); pass batch TSV mutation tables rather than invoking a new process per mutation. Multi-model files use model 0 only.

## Running it

```bash
podman run --rm --network none --device nvidia.com/gpu=all -v "$PWD":/work -w /work \
  ghcr.io/brineylab/toolshed/antifold:1.0.0 \
  antifold score /work/complex.pdb --mutations /work/mutations.tsv --heavy H --light L --antigen A -o /work/scores.tsv
```

## Gotchas

- `assumed_region` IMGT labels (`CDRH1..3`, `FWH1..4`, etc.) assume IMGT numbering; author-numbered structures still produce valid backbone-conditioned predictions, with `assumed_region` reflecting raw residue numbers unless pre-numbered.
- Standard 20 canonical amino acids only (`MSE` is normalized to `MET`; alternate conformations beyond the primary conformer and non-polymer `HETATM` records are stripped prior to backbone featurization).
- Test scope: 520-residue `test/antibody.pdb` and `test/antibody.cif` (`2JEL` chains `L`, `H`, `P`, including insertion codes `H52A` and `L27A`), exceeding the 150-residue non-trivial threshold, verified for PDB/mmCIF agreement, offline ANARCII auto-detection, and multi-mutant scoring.
- Licensing: `oxpig/AntiFold` is licensed under the **BSD 3-Clause License** (`/opt/model/LICENSE`).
