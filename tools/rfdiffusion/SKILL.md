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
`scripts/run_inference.py` and its base, complex, sequence-inpainting, fold,
active-site, and beta checkpoints. The image includes the full code and all
model weights, so inference needs no network. The repository's BSD license
explicitly covers both source and weights. The pinned Rosetta Commons base image supplies
the working legacy DGL environment and all nine checkpoint files from the same
`files.ipd.uw.edu/pub/RFdiffusion/` URLs; its source is replaced here with the
exact commit above. Weights are fetched at image build time, never at run time,
and `/app/RFdiffusion/LICENSE` is shipped beside them.

## Commands

Two separate designed chains, each joining four discontiguous pieces of a p53
peptide motif, with an Mdm2 receptor chain held fixed:

```bash
rfdiffusion inference.input_pdb=1YCR.pdb inference.output_prefix=out/design inference.num_designs=200 'contigmap.contigs=[A25-35/0 10-20/B17-23/5-10/B24-29/10-20/0 10-20/B17-23/5-10/B24-29/10-20]' inference.deterministic=True inference.write_trajectory=False
```

Three noncontiguous segments on one chain, joined by sampled-length scaffold
residues, using the full 50-step default trajectory:

```bash
rfdiffusion inference.input_pdb=antigen.pdb inference.output_prefix=out/spike inference.num_designs=200 'contigmap.contigs=[10-20/A50-65/5-10/A72-80/10-20/A100-108]' inference.deterministic=True inference.write_trajectory=False
```

For a very small active-site motif:

```bash
rfdiffusion inference.input_pdb=enzyme.pdb inference.output_prefix=out/active_site inference.num_designs=200 'contigmap.contigs=[10-100/A1083-1083/10-100/A1051-1051/10-100/A1180-1180]' inference.ckpt_override_path=/app/RFdiffusion/models/ActiveSite_ckpt.pt inference.write_trajectory=False
```

## Inputs and outputs

Upstream Hydra arguments are passed as `key=value`. `inference.input_pdb` is an
experimental or predicted PDB. In `contigmap.contigs`, `A10-25` holds input
chain A residues 10–25 fixed, `10-20` samples a new stretch of that length, and
`/0 ` separates chains (the space after it matters). Different input chains
can be connected in one output chain, as above, so a structural motif need not
come from one chain or one contiguous segment. `inference.num_designs`
controls the sequential sampling loop; use one GPU per independent run.

The output `<prefix>_<n>.pdb` has N/CA/C/O backbone atoms, native residue names
and B-factor 1 on motif residues, and glycine/B-factor 0 on diffused residues.
It is accepted directly by `ligandmpnn@1.1.0`:

```bash
ligandmpnn --pdb_path out/design_0.pdb --out_folder sequences --model_type ligand_mpnn --temperature 0.2 --seed 1 --batch_size 16 --number_of_batches 2
```

A `<prefix>_<n>.trb` beside each PDB records its resolved config, sampled
contig, input/output motif mapping, predicted lDDT trajectory, and measured
sampling time. `inference.write_trajectory=False` suppresses the very large
`traj/` PDBs and does **not** alter sampling. With that option omitted, two
multi-model trajectory PDBs are also written.

This is sequential diffusion, not a batched tensor operation: 200 designs are
produced one at a time by one command, with model initialization and schedule
calculation shared across the loop. Use several independent jobs for parallel
throughput.

## Compute

Tested on A100; this GPU is intentional because the DGL/SE(3)-Transformer
stack uses CUDA 11.6. Per-design wall times and the A100 measurement fixture
are recorded below. The test uses two designed 35-residue chains and the
20-step schedule; production timings at the default 50 steps scale roughly
with `diffuser.T`, with additional system-size dependence.

| Fixture | Steps | Seconds/design |
| --- | ---: | ---: |
| Two 35-residue designed chains + 11 fixed receptor residues | 20 | PENDING |
| Same motif fixture at the default production step count | 50 | PENDING |

Reserving the full per-design runtime for every member of a 200-design run,
plus several minutes for model initialization and first-time IGSO3 schedule
calculation, gives the job time. A100 memory and saturated command throughput
are noted in the test record.

## Running it

```bash
podman run --rm --device nvidia.com/gpu=all -v "$PWD":/work -w /work \
  ghcr.io/brineylab/toolshed/rfdiffusion:1.0.0 \
  rfdiffusion inference.input_pdb=1YCR.pdb inference.output_prefix=out/design inference.num_designs=200 'contigmap.contigs=[A25-35/0 10-20/B17-23/5-10/B24-29/10-20/0 10-20/B17-23/5-10/B24-29/10-20]' inference.deterministic=True inference.write_trajectory=False
```

```bash
srun --gres=gpu:1 --container-image=ghcr.io#brineylab/toolshed/rfdiffusion:1.0.0 \
  --container-mounts="$PWD":/work --container-workdir=/work \
  rfdiffusion inference.input_pdb=1YCR.pdb inference.output_prefix=out/design inference.num_designs=200 'contigmap.contigs=[A25-35/0 10-20/B17-23/5-10/B24-29/10-20/0 10-20/B17-23/5-10/B24-29/10-20]' inference.deterministic=True inference.write_trajectory=False
```

## Gotchas

- Diffusion outputs are intentionally poly-glycine outside the supplied motif;
  sequence assignment belongs to LigandMPNN. The fixtures at every documented
  route keep exact motif backbone coordinates and pass the output directly to
  LigandMPNN when its published image is mounted by Flyloft.
- `inference.deterministic=True` makes the generated scaffold lengths and the
  noise reproducible; each design index gets its own seed. Without it, length
  ranges sample differently between processes.
- A generated-length range is sampled once per design. Set all lengths to an
  equal value (`10-10`) when an exactly sized backbone is required.
- `diffuser.T=20` is a supportable short trajectory, but 50 is upstream's
  recommended default for quality. The smoke test is not a validation of motif
  recapitulation for unseen antigens; each real target still needs pilot
  backbones and downstream refolding.
- `inference.cautious=True` is upstream's default and skips a design index
  whose PDB already exists. Starting a large run in a fresh output directory
  makes accounting unambiguous; restarting in the same directory resumes by
  index.
- The wrapper runs outside `/app/RFdiffusion` because its `contigs.py` shadows
  Hydra's Python dependency when imported from that directory. Hydra command
  handling and run outputs are unchanged.
- IGSO3 schedules are numerical samples, cached under
  `$XDG_CACHE_HOME/rfdiffusion` (or `$TMPDIR/rfdiffusion-cache/rfdiffusion`)
  on their first calculation for each differing `diffuser.T`. They are not
  model weights and are not written into the read-only source tree. For
  reproducible subsequent jobs, share `$XDG_CACHE_HOME`; the test measures
  first-time setup independently of per-design inference.
- The test's 1YCR fixture jointly crosses the relevant thresholds upstream's
  implementation has: discontiguous inpaint spans, multiple designed chains,
  and a separate fixed receptor chain. Two designs exercise the loop's shared
  model/schedule initialization rather than just a one-design smoke path. RF
  has no next-size kernel or batch threshold in its motif path; full-sequence,
  side-chain, and fold-conditioning modes beyond this ask remain untested.
