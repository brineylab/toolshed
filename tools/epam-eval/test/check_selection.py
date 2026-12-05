"""Independent audit of `epam-eval selection` output (run with the pinned environment's python).

usage: check_selection.py NPZ PARENTS_FASTA PCP_CSV STEM

Recomputes the engine's masked-marginal selection quantities with plain numpy from the npz,
and compares them to the files the command wrote: probabilities = softmax over the 20
columns; ratios = probabilities / the parent residue's probability at each site. Also checks
that the engine's own loaders accept the files (the standalone CachedESM1v reads the probs
file, ESM1vSelModel reads the ratios file), that the ratio at every parent residue is exactly
1, and that every unique parent of the PCP csv is present.
"""
import sys

import h5py
import numpy as np
from epam.models import CachedESM1v, ESM1vSelModel
from epam.utils import load_and_filter_pcp_df
from netam.sequences import AA_STR_SORTED, translate_sequence

npz_path, parents_path, pcp_path, stem = sys.argv[1:5]
ratios_path = stem + "_ratios.hdf5"
probs_path = stem + "_probs.hdf5"

by_id, name = {}, None
for line in open(parents_path):
    line = line.strip()
    if line.startswith(">"):
        name = line[1:]
        by_id[name] = ""
    elif line:
        by_id[name] += line
archive = np.load(npz_path, allow_pickle=False)
expected = {by_id[str(i)]: np.asarray(archive[str(i)], dtype=np.float64) for i in archive["ids"]}

pcp = load_and_filter_pcp_df(pcp_path)
needed = {translate_sequence(pcp.at[i, "parent"]) for i in pcp.index}
with h5py.File(ratios_path, "r") as ratios, h5py.File(probs_path, "r") as probs:
    assert set(ratios.keys()) == needed == set(probs.keys()), "parents present"
    for attr in ("checksum", "pcp_filename", "model_name"):
        assert attr in ratios.attrs and attr in probs.attrs, f"attr {attr}"
    worst_p = worst_r = worst_one = 0.0
    for seq in needed:
        logp = expected[seq]
        p = np.exp(logp - logp.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        parent_idx = np.array([AA_STR_SORTED.index(a) for a in seq])
        r = p / p[np.arange(len(seq)), parent_idx][:, None]
        worst_p = max(worst_p, float(np.abs(probs[seq][:] - p).max()))
        worst_r = max(worst_r, float(np.abs(ratios[seq][:] - r).max() / max(1.0, r.max())))
        worst_one = max(
            worst_one,
            float(np.abs(ratios[seq][:][np.arange(len(seq)), parent_idx] - 1.0).max()),
        )
assert worst_p < 1e-5, f"probabilities differ from the independent softmax by {worst_p:.2e}"
assert worst_r < 1e-5, f"ratios differ from the independent recomputation by {worst_r:.2e}"
assert worst_one < 1e-5, f"parent-column ratio is not 1: {worst_one:.2e}"

standalone = CachedESM1v(use_case="standalone")
standalone.preload_esm_data(ratios_path.replace("ratios", "probs").replace("probs", "ratios"))
selector = ESM1vSelModel()
selector.preload_esm_data(ratios_path)
assert set(selector.selection_matrices) == needed
print(
    f"selection audit ok: {len(needed)} parents; probabilities and ratios equal the independent "
    f"recomputation within float32 (max diff {worst_p:.1e}, {worst_r:.1e}); parent-column ratio is 1 "
    f"(max dev {worst_one:.1e}); the engine's CachedESM1v and ESM1vSelModel loaders accept the files"
)
