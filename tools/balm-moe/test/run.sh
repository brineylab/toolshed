set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
test -f /opt/model/LICENSE
test -f /opt/model/config.json
test -f /opt/model/special_tokens_map.json
test -f /opt/model/tokenizer.json
test -f /opt/model/tokenizer_config.json
test -f /opt/model/model.safetensors
balm-moe pll --in sequences.fasta --out "$out/pll.tsv"
balm-moe embed --in sequences.fasta --out "$out/emb.npz"
balm-moe fill --in masked.fasta --out "$out/filled.fasta"
balm-moe matrix --in sequences.fasta --out "$out/matrix.npz"
balm-moe matrix --in flairr_parents.fasta --out "$out/batch_matrix.npz"
python3 -I check.py "$out"
