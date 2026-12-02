set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
test -f /opt/ABLANG-paired/LICENSE
test -f /opt/ABLANG-paired/LICENSE.weights
test -f /opt/ABLANG-paired/model.pt
ablang2 pll --heavy heavy.fasta --light light.fasta --out "$out/pll.tsv"
ablang2 embed --heavy heavy.fasta --light light.fasta --out "$out/emb.npz"
ablang2 fill --heavy masked-heavy.fasta --light masked-light.fasta --out "$out/filled.fasta"
ablang2 matrix --heavy heavy.fasta --light light.fasta --out "$out/matrix.npz"
ablang2 matrix --heavy heavy.fasta --light empty-light.fasta --out "$out/matrix-heavy-only.npz"
ablang2 pll --heavy heavy.fasta --light empty-light.fasta --out "$out/pll-heavy-only.tsv"
ablang2 embed --heavy heavy.fasta --light empty-light.fasta --out "$out/emb-heavy-only.npz"
ablang2 fill --heavy masked-heavy.fasta --light empty-light.fasta --out "$out/filled-heavy-only.fasta"
ablang2 matrix --heavy empty-heavy.fasta --light light.fasta --out "$out/matrix-light-only.npz"
ablang2 pll --heavy empty-heavy.fasta --light light.fasta --out "$out/pll-light-only.tsv"
ablang2 embed --heavy empty-heavy.fasta --light light.fasta --out "$out/emb-light-only.npz"
ablang2 fill --heavy empty-heavy.fasta --light masked-light.fasta --out "$out/filled-light-only.fasta"
if ablang2 pll --heavy empty-heavy.fasta --light empty-light.fasta --out "$out/pll-neither.tsv" >"$out/neither.log" 2>&1; then
    echo "a record with neither chain was accepted" >&2
    exit 1
fi
grep -F "neither a heavy nor a light chain" "$out/neither.log"
if ablang2 pll --heavy heavy.fasta --light mismatched-light.fasta --out "$out/pll-mismatched.tsv" >"$out/mismatched.log" 2>&1; then
    echo "mismatched heavy/light ids were accepted" >&2
    exit 1
fi
grep -F "heavy/light ids differ" "$out/mismatched.log"
python3 -I check.py "$out"
