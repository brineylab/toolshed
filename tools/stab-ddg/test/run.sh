#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

T=$(mktemp -d /tmp/stab-ddg.XXXXXX)
trap 'rm -rf "$T"' EXIT

# Test inline single + double mutations across all 3 bundled checkpoints on 1BRS_AD.pdb (195 aa > kNN=48)
stab-ddg score --structure 1BRS_AD.pdb --chains-a A --chains-b D \
  --mutations KA25A A:H100A D:Y29F A:H100A,D:D39A \
  --out "$T/pdb_stabddg.tsv" --model stabddg --ensemble 4 --seed 0

stab-ddg score --structure 1BRS_AD.pdb --chains-a A --chains-b D \
  --mutations-file mutations.tsv \
  --out "$T/pdb_stability.tsv" --model stability --ensemble 4 --seed 0

stab-ddg score --structure 1BRS_AD.cif --chains-a A --chains-b D \
  --mutations-file mutations.tsv \
  --out "$T/cif_proteinmpnn.tsv" --model proteinmpnn --ensemble 4 --seed 0

python3 -I - "$T/pdb_stabddg.tsv" "$T/pdb_stability.tsv" "$T/cif_proteinmpnn.tsv" <<'PY'
import csv, math, sys

for path, expected_model in [
    (sys.argv[1], "stabddg"),
    (sys.argv[2], "stability"),
    (sys.argv[3], "proteinmpnn"),
]:
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(rows) == 4, f"{path}: expected 4 rows, got {len(rows)}"
    by_mut = {}
    for r in rows:
        assert r["model"] == expected_model, r
        val = float(r["ddg_pred"])
        assert math.isfinite(val), r
        by_mut[r["mutations"]] = val
    print(f"PASS {expected_model}: {by_mut}")
    assert by_mut["A:H100A,D:D39A"] > by_mut["D:Y29F"], (
        f"{expected_model}: expected double hotspot > conservative Y29F, got {by_mut}"
    )
PY
