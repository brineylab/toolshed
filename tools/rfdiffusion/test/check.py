#!/usr/bin/env python3
"""Check exact multi-chain motif recapitulation and backbone PDB structure."""
import math
import pickle
import sys
from pathlib import Path

out = Path(sys.argv[1])
fixture = Path(__file__).with_name(sys.argv[2])
indices = [int(i) for i in sys.argv[3:]]


def ca_atoms(path):
    atoms = {}
    for line in path.read_text().splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            key = (line[21], int(line[22:26]))
            assert key not in atoms, f"duplicate {key} in {path}"
            atoms[key] = (line[17:20], tuple(float(line[30 + j:38 + j]) for j in (0, 8, 16)))
    return atoms


native = ca_atoms(fixture)
motif = [("B", i) for i in range(17, 24)] + [("B", i) for i in range(24, 30)]
assert len(motif) == 13
for i in indices:
    pdb = out / f"design_{i}.pdb"
    trb = out / f"design_{i}.trb"
    assert pdb.is_file() and trb.is_file(), f"missing outputs for design {i}"
    with trb.open("rb") as handle:
        meta = pickle.load(handle)
    # Each ordered copy of the peptide pieces is on its own designed chain.
    mapping = list(zip(meta["con_ref_pdb_idx"], meta["con_hal_pdb_idx"]))
    assert len(mapping) == 26 and [x[0] for x in mapping] == motif * 2, mapping
    generated = ca_atoms(pdb)
    for ref, hal in mapping:
        aa, xyz = generated[hal]
        native_aa, native_xyz = native[ref]
        assert aa == native_aa, (ref, hal, aa, native_aa)
        assert max(abs(x - y) for x, y in zip(xyz, native_xyz)) <= 0.001, (ref, hal, xyz, native_xyz)
    for aa, xyz in generated.values():
        assert all(math.isfinite(x) for x in xyz)
    sampled = meta["sampled_mask"]
    assert len(sampled) == 3 and sampled[0] == "A25-35/0", sampled
    lengths = {tuple(int(n) for n in block.split("-")) for chain in sampled[1:] for block in chain.split("/") if block and not block[0].isalpha()}
    assert all(lo == hi == 3 for lo, hi in lengths), sampled
    names = {hal[0] for _, hal in mapping}
    receptor_chains = {chain for chain, number in generated if chain not in names and ("A", number) in native}
    assert names == {"B", "C"} and receptor_chains == {"A"}, (names, receptor_chains)
    assert meta["config"]["diffuser"]["T"] in (20, 50)
    print(f"design {i}: exact 26-residue/two-chain motif, fixed receptor, finite backbone")

print("PASS: RFdiffusion scaffolds repeated discontiguous motifs on two designed chains")
