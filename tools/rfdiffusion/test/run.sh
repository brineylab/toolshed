#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
T=$(mktemp -d /tmp/rfdiffusion.XXXXXX)
trap 'rm -rf "$T"' EXIT
export XDG_CACHE_HOME="$T/cache"

# Upstream's exact motif-scaffolding smoke command, with its default 50 steps.
rfdiffusion \
  inference.input_pdb="$PWD/5TPN.pdb" \
  inference.output_prefix="$T/upstream/design" \
  'contigmap.contigs=[10-40/A163-181/10-40]' \
  inference.num_designs=3 inference.write_trajectory=False
python3 check.py "$T/upstream" 5TPN.pdb A 163 181 0 1 2

# Join two discontiguous p53 segments on one designed chain, while keeping
# A25-35 fixed as a separate Mdm2 receptor chain from the same multi-chain PDB.
contig='contigmap.contigs=[B17-23/3-3/B24-29/0 A25-35/0]'
rfdiffusion \
  inference.input_pdb="$PWD/1YCR.pdb" \
  inference.output_prefix="$T/discontiguous/design" \
  "$contig" \
  inference.num_designs=2 inference.deterministic=True \
  inference.write_trajectory=False
python3 check.py "$T/discontiguous" 1YCR.pdb B 17 29 0 1

# Measure the same multi-chain motif route at 20 diffusion steps.
rfdiffusion \
  inference.input_pdb="$PWD/1YCR.pdb" \
  inference.output_prefix="$T/discontiguous20/design" \
  "$contig" \
  inference.num_designs=2 diffuser.T=20 inference.deterministic=True \
  inference.write_trajectory=False
python3 check.py "$T/discontiguous20" 1YCR.pdb B 17 29 0 1
