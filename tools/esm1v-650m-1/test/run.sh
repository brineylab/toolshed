set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
# the license the skill says rides beside the weights (Gotchas)
test -f /opt/model/LICENSE
esm1v pll --in seqs.fasta --out "$out/pll.tsv"
esm1v embed --in seqs.fasta --out "$out/emb.npz"
esm1v fill --in masked.fasta --out "$out/filled.fasta"
esm1v contacts --in contacts.fasta --out "$out/contacts.npz"
# The matrix timing is from this command alone. The float64 verification below
# is a separate process, after matrix has exited and written its output.
esm1v matrix --in flairr_parents.fasta --out "$out/matrix.npz" | tee "$out/matrix-timing.txt"
esm1v matrix --in seqs.fasta --out "$out/fixture-matrix.npz"
python3 -I check.py "$out/pll.tsv" "$out/emb.npz" "$out/filled.fasta" "$out/contacts.npz" "$out/matrix.npz" "$out/fixture-matrix.npz"
