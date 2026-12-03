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

# Repeat a discontiguous motif on two designed chains, joined across different
# input chains; A25-35 is a separate fixed Mdm2 receptor chain.
rfdiffusion \
  inference.input_pdb="$PWD/1YCR.pdb" \
  inference.output_prefix="$T/discontiguous/design" \
  'contigmap.contigs=[A25-35/0 3-3/B17-23/3-3/B24-29/3-3/0 3-3/B17-23/3-3/B24-29/3-3]' \
  inference.num_designs=2 diffuser.T=20 inference.deterministic=True \
  inference.write_trajectory=False
python3 check.py "$T/discontiguous" 1YCR.pdb B 17 29 0 1

# Keep the measured 50-step multi-chain case for sizing larger design jobs.
rfdiffusion \
  inference.input_pdb="$PWD/1YCR.pdb" \
  inference.output_prefix="$T/multichain50/design" \
  'contigmap.contigs=[A25-35/0 3-3/B17-23/3-3/B24-29/3-3/0 3-3/B17-23/3-3/B24-29/3-3]' \
  inference.num_designs=2 inference.deterministic=True \
  inference.write_trajectory=False
python3 check.py "$T/multichain50" 1YCR.pdb B 17 29 0 1
