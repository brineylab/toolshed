set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
test -f /opt/model/LICENSE
test -f /opt/model/config.json
test -f /opt/model/merges.txt
test -f /opt/model/vocab.json
test -f /opt/model/pytorch_model.bin
natural-antibody-human-heavy pll --in sequences.fasta --out "$out/pll.tsv"
natural-antibody-human-heavy embed --in sequences.fasta --out "$out/emb.npz"
natural-antibody-human-heavy fill --in masked.fasta --out "$out/filled.fasta"
natural-antibody-human-heavy matrix --in sequences.fasta --out "$out/matrix.npz"
natural-antibody-human-heavy matrix --in flairr_parents.fasta --out "$out/batch_matrix.npz"
python3 -I check.py "$out"
