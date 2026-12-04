set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
test -f /opt/model/LICENSE
test -f /opt/model/config.json
test -f /opt/model/merges.txt
test -f /opt/model/special_tokens_map.json
test -f /opt/model/tokenizer_config.json
test -f /opt/model/vocab.json
test -f /opt/model/model.safetensors
ab-roberta pll --in sequences.fasta --out "$out/pll.tsv"
ab-roberta embed --in sequences.fasta --out "$out/emb.npz"
ab-roberta fill --in masked.fasta --out "$out/filled.fasta"
ab-roberta matrix --in sequences.fasta --out "$out/matrix.npz"
ab-roberta matrix --in flairr_parents.fasta --out "$out/batch_matrix.npz"
python3 -I check.py "$out"
