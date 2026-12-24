#!/usr/bin/env bash
set -euo pipefail

rm -f /tmp/thermompnn_pdb.tsv /tmp/thermompnn_cif.tsv /tmp/thermompnn_ssm.tsv

# 1. Score PDB complex
thermompnn score /toolshed/test/1BRS_AD.pdb \
  --mutations /toolshed/test/mutations.tsv \
  --chains A,D -o /tmp/thermompnn_pdb.tsv

# 2. Score mmCIF complex
thermompnn score /toolshed/test/1BRS_AD.cif \
  --mutations /toolshed/test/mutations.tsv \
  --chains A,D -o /tmp/thermompnn_cif.tsv

# 3. Full SSM scan on chain A in complex context
thermompnn ssm /toolshed/test/1BRS_AD.pdb \
  --chain A --chains A,D -o /tmp/thermompnn_ssm.tsv

python3 -I - <<'EOF'
import math, pandas as pd

df_pdb = pd.read_csv("/tmp/thermompnn_pdb.tsv", sep="\t")
df_cif = pd.read_csv("/tmp/thermompnn_cif.tsv", sep="\t")
assert len(df_pdb) == 6 and len(df_cif) == 6
assert all(math.isfinite(x) for x in df_pdb["ddg_kcal_mol"])
assert all(math.isfinite(x) for x in df_cif["ddg_kcal_mol"])
max_diff = (df_pdb["ddg_kcal_mol"] - df_cif["ddg_kcal_mol"]).abs().max()
assert max_diff < 1e-4, f"PDB vs CIF mismatch: {max_diff}"

# Check additive double mutant
s_sum = df_pdb.loc[df_pdb["id"] == "a_k25a", "ddg_kcal_mol"].iloc[0] + df_pdb.loc[df_pdb["id"] == "d_y29a", "ddg_kcal_mol"].iloc[0]
s_dbl = df_pdb.loc[df_pdb["id"] == "double_ad", "ddg_kcal_mol"].iloc[0]
assert abs(s_sum - s_dbl) < 1e-4, f"additive sum mismatch: {s_sum} vs {s_dbl}"

df_ssm = pd.read_csv("/tmp/thermompnn_ssm.tsv", sep="\t")
assert len(df_ssm) > 1500, f"expected full chain A SSM rows, got {len(df_ssm)}"
assert all(math.isfinite(x) for x in df_ssm["ddg_kcal_mol"])
print("thermompnn tests passed cleanly")
EOF
