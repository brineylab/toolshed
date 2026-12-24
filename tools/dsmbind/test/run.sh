#!/usr/bin/env bash
set -euo pipefail

rm -f /tmp/dsmbind_skempi_pdb.tsv /tmp/dsmbind_skempi_cif.tsv /tmp/dsmbind_ab.tsv

# 1. SKEMPI PPI model on PDB (mutations + complex)
dsmbind score /toolshed/test/1BRS_AD.pdb \
  --model skempi --binder A --target D \
  --mutations /toolshed/test/mutations_skempi.tsv \
  -o /tmp/dsmbind_skempi_pdb.tsv

# 2. SKEMPI PPI model on mmCIF (mutations parity check)
dsmbind score /toolshed/test/1BRS_AD.cif \
  --model skempi --binder A --target D \
  --mutations /toolshed/test/mutations_skempi.tsv \
  -o /tmp/dsmbind_skempi_cif.tsv

# 3. Antibody-antigen model on 520-residue 2JEL complex
dsmbind score /toolshed/test/antibody.pdb \
  --model antibody --binder H,L --target P \
  --mutations /toolshed/test/mutations_ab.tsv \
  -o /tmp/dsmbind_ab.tsv

python3 -I - <<'EOF'
import math, pandas as pd

for p in ("/tmp/dsmbind_skempi_pdb.tsv", "/tmp/dsmbind_skempi_cif.tsv", "/tmp/dsmbind_ab.tsv"):
    df = pd.read_csv(p, sep="\t")
    assert len(df) == 3, f"expected 3 rows in {p}, got {len(df)}"
    for col in ("wt_score", "mut_score", "delta_score", "ddg_proxy"):
        assert all(math.isfinite(x) for x in df[col]), f"non-finite {col} in {p}"

df_pdb = pd.read_csv("/tmp/dsmbind_skempi_pdb.tsv", sep="\t")
df_cif = pd.read_csv("/tmp/dsmbind_skempi_cif.tsv", sep="\t")
max_diff = (df_pdb["wt_score"] - df_cif["wt_score"]).abs().max()
assert max_diff < 1e-3, f"PDB vs CIF mismatch: {max_diff}"
print("dsmbind tests passed cleanly")
EOF
