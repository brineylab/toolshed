---
name: opendde
description: "OpenDDE v2 all-atom structure prediction: co-folds proteins, DNA, RNA, ligands, and ions with the 1B-parameter general cofold model, single-sequence or with MSAs, and reports pLDDT, pTM, and ipTM per sample."
metadata:
  version: 2.0.0
---
# opendde

Image: `ghcr.io/brineylab/toolshed/opendde:2.0.0`

OpenDDE 2.0.0 (`opendde` 2.0.0, code tag `v2.0.0`) runs its general cofold model `opendde_v2`: 1,021,060,914 parameters, training data through 2025-06-30. The image is the official `aurekaresearch/opendde:v2` linux/amd64 image (python 3.13, PyTorch 2.12, CUDA 13.0) with its OpenDDE-Kernel GPU acceleration, plus the general cofold checkpoint `opendde_v2.pt` and CCD-derived common files. These are pinned to Hugging Face revision `e37b53cd1a703bb96a51daa48981126721768369`, checked against upstream's sizes and SHA-256s, and available under `$OPENDDE_ROOT_DIR` (`/opt/opendde`) without network access.

Redistribution and use of the checkpoint are governed by the **OpenDDE-v2 Community License**, not v1's Apache-2.0 license. Its copyright and both upstream license texts are at `$OPENDDE_ROOT_DIR`. Research, evaluation and benchmarking are permitted. An External Model Service or commissioned model run requires Aureka's prior written agreement; users of a hosted or commissioned service must verify this with the operator. A pipeline molecule to which v2 materially contributed carries the license's attribution obligations. The model outputs are not relicensed by this image.

## Commands

```bash
opendde pred -i input.json -o out -n opendde_v2 --use_msa false --use_template false --use_rna_msa false --seeds 0 --sample 1 --step 200 --cycle 10 --dtype bf16
opendde pred -i input_msa.json -o out -n opendde_v2 --use_msa true --use_template false --use_rna_msa false --seeds 0 --sample 1 --step 200 --cycle 10 --dtype bf16
opendde doctor
```

`-i` is an input JSON or a directory of input JSONs; `-o` is the output root. Many jobs in one file reuse one checkpoint load. `--use_msa true` with every protein chain's A3M named by `unpairedMsaPath` reads those shared files without a search. `--seeds` overrides JSON `modelSeeds`; `--sample` is diffusion samples per seed. The upstream recommended schedule is 10 cycles and 200 diffusion steps. `OPENDDE_KERNEL=0` disables OpenDDE-Kernel; `--trimul_kernel` and `--triatt_kernel` select `auto`, `cuequivariance`, or `torch`.

## Inputs and outputs

A JSON top-level list contains jobs with `name`, optional `modelSeeds`, and `sequences`. Each entity has one protein, DNA, RNA, ligand or ion key and a `count`; protein chains have a sequence and can have `id`, `unpairedMsaPath`, and `pairedMsaPath`. Use absolute A3M paths when invoking the image from another directory. No templates are needed for the documented commands. A homodimer input and its A3M variant are included at `/toolshed/test/hivpr.json` and `/toolshed/test/hivpr_msa.json`; commands from that directory are the two above.

Outputs land under `out/<name>/seed_<seed>/predictions/`, with `<name>_sample_<rank>.cif` and `<name>_summary_confidence_sample_<rank>.json` per sample. B-factor fields hold atom pLDDT (0--100); the summary includes pTM, ipTM, ranking score, clash status, chain pTM/ipTM, and chain-pair ipTM. `--need_atom_confidence false` suppresses the large full-confidence JSON, but preserves CIF pLDDT and summary metrics.

## Compute

One CUDA GPU and bfloat16. Runtime and memory grow with token count and diffusion steps. The test folds a 198-residue homodimer twice on one GPU, measures its time and peak GPU memory, and is capped at 30 minutes; the test record reports the hardware and measured cost. Antibody--antigen complexes and larger proteins were not measured by that fixture. Keep compiled kernel caches on writable storage; the official image includes GCC for runtime kernel compilation.

## Running it

On a GPU laptop, from a directory containing `input_msa.json`:

```bash
podman run --rm --device nvidia.com/gpu=all -v "$PWD":/work -w /work ghcr.io/brineylab/toolshed/opendde:2.0.0 opendde pred -i input_msa.json -o out -n opendde_v2 --use_msa true --use_template false --use_rna_msa false --seeds 0 --sample 1 --step 200 --cycle 10 --dtype bf16
```

On a Slurm cluster with pyxis:

```bash
srun --gres=gpu:1 --container-image=ghcr.io#brineylab/toolshed/opendde:2.0.0 --container-mounts="$PWD":/work --container-workdir=/work opendde pred -i input_msa.json -o out -n opendde_v2 --use_msa true --use_template false --use_rna_msa false --seeds 0 --sample 1 --step 200 --cycle 10 --dtype bf16
```

## Gotchas

- Give every protein entity a valid A3M in MSA mode. Otherwise `opendde pred` can call the shared ColabFold server; a missing file must not silently become a new MSA search. Shared MSAs can be referenced by many jobs and need not be copied next to the JSON.
- Single-sequence folding is generally less accurate than MSA folding. The v1 fixture's MSA fold was close to its crystal structure; the check verifies this behavior with v2 and a fixed 128-row A3M.
- The 198-residue fixture crosses the 100-residue accelerated-kernel threshold, but is much smaller than an antibody--antigen complex. Pilot the actual complex size before a production sweep.
- Only the general cofold checkpoint `opendde_v2.pt` is included. The design checkpoint, both v1 checkpoints, and template/RNA-MSA search databases are not. Templates and RNA MSAs are disabled by the documented predictions.
- Upstream calls the 10-cycle/200-step schedule its stable default and notes that 25 steps is a speed--accuracy tradeoff. This image does not change that schedule.
- Code and v1 weights are Apache-2.0; the v2 weights and their redistribution/use conditions are under the OpenDDE-v2 Community License as described above.
