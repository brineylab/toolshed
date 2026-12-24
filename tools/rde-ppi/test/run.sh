#!/usr/bin/env bash
set -euo pipefail

rm -f /tmp/rde_pdb.tsv /tmp/rde_cif.tsv

# 1. Score single and double mutants on PDB
rde-ppi score /toolshed/test/1BRS_AD.pdb \
  --mutations /toolshed/test/mutations.tsv \
  -o /tmp/rde_pdb.tsv

# 2. Score identical variants on mmCIF
rde-ppi score /toolshed/test/1BRS_AD.cif \
  --mutations /toolshed/test/mutations.tsv \
  -o /tmp/rde_cif.tsv

python3 -I - <<'EOF'
import math, pandas as pd

df_pdb = pd.read_csv("/tmp/rde_pdb.tsv", sep="\t")
df_cif = pd.read_csv("/tmp/rde_cif.tsv", sep="\t")
assert len(df_pdb) == 6 and len(df_cif) == 6
for df in (df_pdb, df_cif):
    for col in ("ddg_kcal_mol", "ddg_std", "fold0", "fold1", "fold2"):
        assert all(math.isfinite(x) for x in df[col]), f"non-finite {col}"

max_diff = (df_pdb["ddg_kcal_mol"] - df_cif["ddg_kcal_mol"]).abs().max()
assert max_diff < 1e-3, f"PDB vs CIF mismatch: {max_diff}"

# Multi-mutant count check
assert int(df_pdb.loc[df_pdb["id"] == "double_ad", "num_mutations"].iloc[0]) == 2
print("rde-ppi tests passed cleanly")
EOF
