set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
e1-600m contacts --in seqs.fasta --out "$out/contacts.npz"
e1-600m matrix --in seqs.fasta --out "$out/matrix.npz"
python3 -I check.py "$out/contacts.npz" "$out/matrix.npz"
