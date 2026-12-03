#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
T=$(mktemp -d /tmp/rfdiffusion.XXXXXX)
trap 'rm -rf "$T"' EXIT
export XDG_CACHE_HOME="$T/cache"
work="$T/work"
mkdir -p "$work"
cp 5TPN.pdb 1YCR.pdb "$work/"
cd "$work"

# Upstream's documented motif-scaffolding command, with relative paths and its
# default 50 steps; inputs and outputs resolve in the caller's directory.
rfdiffusion \
  inference.input_pdb=5TPN.pdb \
  inference.output_prefix=out/motif \
  'contigmap.contigs=[10-40/A163-181/10-40]' \
  inference.num_designs=3 inference.write_trajectory=False
python3 /toolshed/test/check.py relative out/motif 5TPN.pdb A 163 181 0 1 2

# Join two discontiguous p53 segments on one designed chain, while keeping
# A25-35 fixed as a separate Mdm2 receptor chain from the same multi-chain PDB.
contig='contigmap.contigs=[B17-23/3-3/B24-29/0 A25-35/0]'
mv out discontiguous
rfdiffusion \
  inference.input_pdb=1YCR.pdb \
  inference.output_prefix=out/design \
  "$contig" \
  inference.num_designs=2 inference.deterministic=True \
  inference.write_trajectory=False
python3 /toolshed/test/check.py relative out/design 1YCR.pdb B 17 29 0 1

# Measure the same multi-chain motif route at 20 diffusion steps.
mv out discontiguous20
rfdiffusion \
  inference.input_pdb=1YCR.pdb \
  inference.output_prefix=out/design \
  "$contig" \
  inference.num_designs=2 diffuser.T=20 inference.deterministic=True \
  inference.write_trajectory=False
python3 /toolshed/test/check.py relative discontiguous20/out/design 1YCR.pdb B 17 29 0 1
