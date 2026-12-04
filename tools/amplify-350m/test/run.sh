set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
# the license the skill says rides beside the weights (Gotchas)
test -f /opt/model/LICENSE
amplify-350m pll --in seqs.fasta --out "$out/pll.tsv"
amplify-350m embed --in seqs.fasta --out "$out/emb.npz"
amplify-350m fill --in masked.fasta --out "$out/filled.fasta"
amplify-350m matrix --in seqs.fasta --out "$out/matrix.npz"
python3 -I check.py "$out/pll.tsv" "$out/emb.npz" "$out/filled.fasta" "$out/matrix.npz"
