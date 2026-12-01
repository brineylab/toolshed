set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
test -f /opt/model/LICENSE
test -f /opt/model/config.json
test -f /opt/model/model.safetensors
test -f /opt/model/vocab.txt
for case in paired heavy-only light-only; do
  if [[ "$case" == paired ]]; then
    heavy=heavy.fasta
    light=light.fasta
    masked_heavy=masked-heavy.fasta
    masked_light=masked-light.fasta
  elif [[ "$case" == heavy-only ]]; then
    heavy=heavy.fasta
    light=empty.fasta
    masked_heavy=masked-heavy.fasta
    masked_light=empty.fasta
  else
    heavy=empty.fasta
    light=light.fasta
    masked_heavy=empty.fasta
    masked_light=masked-light.fasta
  fi
  antiberta2 pll --heavy "$heavy" --light "$light" --out "$out/$case-pll.tsv"
  antiberta2 embed --heavy "$heavy" --light "$light" --out "$out/$case-emb.npz"
  antiberta2 fill --heavy "$masked_heavy" --light "$masked_light" --out "$out/$case-filled.fasta"
  antiberta2 matrix --heavy "$heavy" --light "$light" --out "$out/$case-matrix.npz"
done
python3 -I check.py "$out"
