set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
dplm contacts --in seqs.fasta --out "$out/contacts.npz"
dplm matrix --in matrix.fasta --out "$out/matrix.npz"
python3 -I check.py "$out/contacts.npz" "$out/matrix.npz"
