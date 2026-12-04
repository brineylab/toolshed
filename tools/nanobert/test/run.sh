set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
test -f /opt/model/LICENSE
test -f /opt/model/config.json
test -f /opt/model/merges.txt
test -f /opt/model/vocab.json
test -f /opt/model/pytorch_model.bin
nanobert pll --in sequences.fasta --out "$out/pll.tsv"
nanobert embed --in sequences.fasta --out "$out/emb.npz"
nanobert fill --in masked.fasta --out "$out/filled.fasta"
nanobert matrix --in sequences.fasta --out "$out/matrix.npz"
nanobert matrix --in flairr_parents.fasta --out "$out/batch_matrix.npz"
python3 -I check.py "$out"
