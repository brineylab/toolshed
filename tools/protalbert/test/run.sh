set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
# the license the skill says rides beside the weights (Gotchas)
test -f /opt/model/LICENSE
protalbert contacts --in seqs.fasta --out "$out/contacts.npz"
protalbert matrix --in matrix.fasta --out "$out/matrix.npz"
python3 -I check.py "$out/contacts.npz" "$out/matrix.npz"
