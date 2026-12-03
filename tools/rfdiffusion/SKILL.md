---
name: rfdiffusion
description: "RFdiffusion v1 generates protein backbones around fixed structure motifs, including discontiguous segments and multiple chains. Reach for it when an experimental or predicted PDB supplies the residues an immunogen or other designed protein must present; its PDB outputs feed LigandMPNN directly."
metadata:
  version: 1.0.0
---
# rfdiffusion

Image: `ghcr.io/brineylab/toolshed/rfdiffusion:1.0.0`

This is RFdiffusion v1 from `RosettaCommons/RFdiffusion`, pinned at commit
`86507b6538f51fce57b5a72477165f03999ed7ae`, running upstream's own
`scripts/run_inference.py` and its bundled base, complex, sequence-inpainting,
fold, active-site, and beta checkpoints. The image uses the exact pinned
Rosetta Commons CUDA 11.6 runtime rather than rebuilding its legacy Python
environment, and includes all model weights, so inference needs no network.
The repository's BSD license covers both source and weights; `/app/RFdiffusion/LICENSE`
ships beside them.

## Commands

Upstream's RSV-F motif-scaffolding example: scaffold fixed residues A163–181
with sampled-length extensions on both sides and generate three backbones at
the default 50 diffusion steps:

```bash
rfdiffusion inference.input_pdb=5TPN.pdb inference.output_prefix=out/motif 'contigmap.contigs=[10-40/A163-181/10-40]' inference.num_designs=3 inference.write_trajectory=False
```

Two discontiguous p53 peptide segments joined by new residues on one designed
chain; A25–35 is a separate Mdm2 receptor chain held fixed from the same
multi-chain input PDB. Increase `inference.num_designs` to 200 for a production
batch:

```bash
rfdiffusion inference.input_pdb=1YCR.pdb inference.output_prefix=out/design inference.num_designs=200 'contigmap.contigs=[B17-23/3-3/B24-29/0 A25-35/0]' inference.deterministic=True inference.write_trajectory=False
```

Three motif segments on one antigen chain, joined by sampled-length scaffold
residues:

```bash
rfdiffusion inference.input_pdb=antigen.pdb inference.output_prefix=out/spike inference.num_designs=200 'contigmap.contigs=[10-20/A50-65/5-10/A72-80/10-20/A100-108]' inference.deterministic=True inference.write_trajectory=False
```

## Inputs and outputs

Upstream Hydra arguments are passed as `key=value`. `inference.input_pdb` is an
experimental or predicted PDB. In `contigmap.contigs`, `A10-25` holds input
chain A residues 10–25 fixed, `10-20` samples a new stretch of that length, and
`/0 ` separates output chains (the space after it matters). Separate segments
from different input chains can be included in one contig string and joined by
new residues; they need not form one contiguous stretch or come from one chain.
`inference.num_designs` controls the sequential sampling loop; use one GPU per
independent run.

The output `<prefix>_<n>.pdb` has N/CA/C/O backbone atoms, native residue names
and B-factor 1 on motif residues, and glycine/B-factor 0 on diffused residues.
It is intended for direct use by `ligandmpnn@1.1.0`; this downstream handoff is
expected from the PDB format but was not exercised by this tool's test:

```bash
ligandmpnn --pdb_path out/design_0.pdb --out_folder sequences --model_type ligand_mpnn --temperature 0.2 --seed 1 --batch_size 16 --number_of_batches 2
```

A `<prefix>_<n>.trb` beside each PDB records its resolved config, sampled
contig, input/output motif mapping, predicted lDDT trajectory, and sampling
time. `inference.write_trajectory=False` suppresses the very large `traj/`
PDBs and does not alter sampling. Diffusion is sequential, not batched: model
initialization and schedule calculation are shared across designs in one
command; use independent jobs for parallel throughput.

## Compute

One A100 is the intended hardware because the DGL/SE(3)-Transformer stack uses
CUDA 11.6. Times below are upstream-reported per-design `time` values from the
`.trb` files, excluding one-time model initialization and first-use IGSO3
schedule calculation. Larger backbones cost more, so reserve per-design time
for every member of a few-hundred-design run plus initialization overhead.

| Fixture, designs | Steps | Seconds/design |
| --- | ---: | ---: |
| 1YCR, 16-residue designed chain with two separate p53 segments + 11 fixed Mdm2 receptor residues (2 designs) | 20 | See test record |
| Same 1YCR motif fixture (2 designs) | 50 | About 20–23 seconds |
| 5TPN A163–181, 39–99 residues total (3 designs) | 50 | About 20–22 seconds |

## Running it

On a laptop, from the directory holding the input PDB:

```bash
podman run --rm --device nvidia.com/gpu=all -v "$PWD":/work -w /work \
  --entrypoint /usr/local/bin/rfdiffusion \
  ghcr.io/brineylab/toolshed/rfdiffusion:1.0.0 \
  inference.input_pdb=5TPN.pdb inference.output_prefix=out/motif 'contigmap.contigs=[10-40/A163-181/10-40]' inference.num_designs=3 inference.write_trajectory=False
```

On a Slurm cluster with pyxis:

```bash
srun --gres=gpu:1 --container-image=ghcr.io#brineylab/toolshed/rfdiffusion:1.0.0 \
  --container-mounts="$PWD":/work --container-workdir=/work \
  rfdiffusion inference.input_pdb=5TPN.pdb inference.output_prefix=out/motif 'contigmap.contigs=[10-40/A163-181/10-40]' inference.num_designs=3 inference.write_trajectory=False
```

## Gotchas

- Diffusion outputs are intentionally poly-glycine outside the supplied motif;
  sequence assignment belongs to LigandMPNN. The image test checks the exact
  native/generated motif residue mapping and amino-acid identities, finite
  N/CA/C/O coordinates, and a rigidly aligned motif-backbone RMSD below 2 Å
  for every smoke-test output, plus shared-loop batch generation. This is a
  smoke bound, not a design-quality threshold. Upstream writes its
  final model prediction without applying the intermediate denoising
  motif-alignment operation, so absolute coordinates and ideal geometry are not
  expected to match exactly. The documented LigandMPNN handoff and command
  are expected from the output format but are unverified by this image's test.
- `inference.deterministic=True` makes scaffold length sampling and noise
  reproducible; each design index gets its own seed. Without it, length ranges
  sample differently between processes.
- A generated-length range is sampled once per design. Set equal bounds
  (`10-10`) when an exactly sized backbone is required.
- `diffuser.T=20` shortens the trajectory, but 50 is upstream's recommended
  default for quality. The smoke test does not establish design quality for
  unseen antigens; real targets still need pilot backbones and refolding.
- `inference.cautious=True` is upstream's default and skips a design index
  whose PDB already exists. Start a large run in a fresh output directory;
  restarting in the same directory resumes by index.
- The wrapper runs outside `/app/RFdiffusion` only when invoked from that
  source tree, where its `contigs.py` shadows Hydra's Python dependency.
  Elsewhere it keeps the caller's working directory, so Hydra arguments and
  relative input and output paths are unchanged.
- IGSO3 schedules are numerical samples cached under
  `$XDG_CACHE_HOME/rfdiffusion` (or `$TMPDIR/rfdiffusion-cache/rfdiffusion`)
  on first calculation for each differing `diffuser.T`. They are not model
  weights. Share `$XDG_CACHE_HOME` between jobs to reuse them.
- The 5TPN fixture is upstream's own complete PDB archive input and exercises
  the documented 3-design default-step motif route. The compact 1YCR fixture
  crosses discontiguous motif segments, two separately designed chains, and a
  fixed receptor chain; two outputs exercise reused model/schedule setup. RF
  has no next-size kernel or batch threshold in this motif path. Side-chain,
  fold-conditioning, and other modes outside motif scaffolding are not covered.
- The 5TPN and 1YCR test structures are PDB archive data (5TPN source:
  `https://files.rcsb.org/download/5TPN.pdb`; 1YCR source:
  `https://files.rcsb.org/download/1YCR.pdb`).
- Upstream writes each designed chain with the motif's input-chain letter and
  renumbers it from 1, independent of the chain letters in its internal contig
  mapping. Fixed receptor residues keep their input author identities. Give
  separately designed targets distinct input-chain identities: repeating the
  same input-chain motif on multiple output chains produces colliding PDB
  identities. The tested 1YCR example joins its p53 segments into one designed
  chain and holds Mdm2 fixed on another.
