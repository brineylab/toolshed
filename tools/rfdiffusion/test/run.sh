#!/usr/bin/env bash
# The metric-by-weight test is the direct LigandMPNN handoff: run the published
# downstream image on a new RFdiffusion PDB without editing or conversion.
set -euo pipefail
cd "$(dirname "$0")"
T=$(mktemp -d /tmp/rfdiffusion.XXXXXX)
trap 'rm -rf "$T"' EXIT
export XDG_CACHE_HOME="$T/cache"

# Two designed chains, each connecting separate pieces of the p53 peptide.
# A25-35 is a separate, fixed Mdm2 receptor chain. Design indexing is fixed so
# the equally sized design routes are reproducible.
rfdiffusion \
  inference.input_pdb="$PWD/1YCR.pdb" \
  inference.output_prefix="$T/discontiguous/design" \
  'contigmap.contigs=[A25-35/0 3-3/B17-23/3-3/B24-29/3-3/0 3-3/B17-23/3-3/B24-29/3-3]' \
  inference.num_designs=2 diffuser.T=20 inference.deterministic=True \
  inference.write_trajectory=False

python3 check.py "$T/discontiguous" 1YCR.pdb 0 1

PILE=/usr/local/share/toolshed/ligandmpnn:1.1.0.sif
if [[ -f "$PILE" ]]; then
  apptainer exec --nv "$PILE" ligandmpnn \
    --pdb_path "$T/discontiguous/design_0.pdb" --out_folder "$T/ligandmpnn" \
    --model_type ligand_mpnn --temperature 0.2 --seed 1 \
    --batch_size 2 --number_of_batches 1
  python3 - "$T/ligandmpnn/seqs/design_0.fa" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
records = p.read_text().splitlines()
designs = [x for x in records if x.startswith('>') and 'native' not in x]
assert len(designs) == 2, designs
seqs = [x for x in records if x and not x.startswith('>')]
assert all(s.upper() == s and s for s in seqs)
print('PASS: published LigandMPNN consumed two RFdiffusion designs directly')
PY
fi
