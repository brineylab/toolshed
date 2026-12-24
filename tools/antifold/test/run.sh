#!/usr/bin/env bash
set -euo pipefail

rm -f /tmp/antifold_pdb.tsv /tmp/antifold_cif.tsv /tmp/antifold_auto.tsv /tmp/antifold_logprobs.tsv

# 1. Explicit Ab+Ag complex scoring on PDB
antifold score /toolshed/test/antibody.pdb \
  --mutations /toolshed/test/mutations.tsv \
  --heavy H --light L --antigen P \
  -o /tmp/antifold_pdb.tsv

# 2. Same complex from mmCIF
antifold score /toolshed/test/antibody.cif \
  --mutations /toolshed/test/mutations.tsv \
  --heavy H --light L --antigen P \
  -o /tmp/antifold_cif.tsv

# 3. Auto-detection via bundled ANARCII offline + inline multi-mutant
antifold score /toolshed/test/antibody.pdb \
  --mutations "H:Y27A;H:Y27A,L:S26A" \
  -o /tmp/antifold_auto.tsv

# 4. Per-residue log-probabilities
antifold logprobs /toolshed/test/antibody.pdb \
  --heavy H --light L --antigen P \
  -o /tmp/antifold_logprobs.tsv

python3 -I - <<'EOF'
import math, pandas as pd

for p in ("/tmp/antifold_pdb.tsv", "/tmp/antifold_cif.tsv"):
    df = pd.read_csv(p, sep="\t")
    assert len(df) == 5, f"expected 5 rows in {p}, got {len(df)}"
    for col in ("log_odds", "ddg_proxy", "wt_logp", "mut_logp", "mean_perplexity"):
        assert all(math.isfinite(x) for x in df[col]), f"non-finite {col} in {p}"

df_pdb = pd.read_csv("/tmp/antifold_pdb.tsv", sep="\t")
df_cif = pd.read_csv("/tmp/antifold_cif.tsv", sep="\t")
max_diff = (df_pdb["log_odds"] - df_cif["log_odds"]).abs().max()
assert max_diff < 1e-3, f"PDB vs CIF mismatch: {max_diff}"

df_auto = pd.read_csv("/tmp/antifold_auto.tsv", sep="\t")
assert len(df_auto) == 2

df_lp = pd.read_csv("/tmp/antifold_logprobs.tsv", sep="\t")
assert len(df_lp) >= 500, f"expected full 520-residue complex, got {len(df_lp)}"
print("antifold tests passed cleanly")
EOF
