#!/usr/bin/env python3
"""Check exact motif recapitulation and backbone PDB structure."""
import math
import pickle
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
fixture_path = Path(__file__).with_name(sys.argv[2])
chain, start, end = sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
indices = [int(i) for i in sys.argv[6:]]


def backbone_atoms(path):
    atoms = {}
    for line in path.read_text().splitlines():
        if line.startswith("ATOM") and line[12:16].strip() in {"N", "CA", "C", "O"}:
            # Insertion codes are part of the author residue identity, like
            # upstream's own parser. H111, H111A and H111B are three residues.
            key = (line[21], int(line[22:26]), line[26].strip(), line[12:16].strip())
            assert key not in atoms, f"duplicate {key} in {path}"
            xyz = tuple(float(line[30 + j:38 + j]) for j in (0, 8, 16))
            assert all(math.isfinite(x) for x in xyz), (key, xyz)
            atoms[key] = (line[17:20], xyz)
    return atoms


def motif_rmsd(native, generated, motif):
    # run_inference.py writes denoised_xyz_stack[0], the final model prediction,
    # rather than get_next_pose's motif-aligned coordinates. Compare shapes after
    # a rigid fit, while retaining the exact native/generated residue mapping.
    native_xyz = []
    generated_xyz = []
    for ref, hal in motif:
        for atom in ("N", "CA", "C", "O"):
            native_key = (*ref, "", atom)
            generated_key = (*hal[:2], "", atom) if len(hal) == 2 else (*hal, atom)
            assert generated_key in generated, (ref, hal, atom)
            assert native_key in native, (ref, atom)
            native_aa, native_coord = native[native_key]
            generated_aa, generated_coord = generated[generated_key]
            assert generated_aa == native_aa, (ref, hal, atom, generated_aa, native_aa)
            native_xyz.append(native_coord)
            generated_xyz.append(generated_coord)
    native_xyz = np.array(native_xyz)
    generated_xyz = np.array(generated_xyz)
    native_centered = native_xyz - native_xyz.mean(axis=0)
    generated_centered = generated_xyz - generated_xyz.mean(axis=0)
    u, _, vt = np.linalg.svd(generated_centered.T @ native_centered)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    aligned = generated_centered @ u @ vt
    return float(np.sqrt(np.mean(np.sum((aligned - native_centered) ** 2, axis=1))))


native = backbone_atoms(fixture_path)
motif = [(chain, i) for i in range(start, end + 1)]
for i in indices:
    pdb = out / f"design_{i}.pdb"
    trb = out / f"design_{i}.trb"
    assert pdb.is_file() and trb.is_file(), f"missing outputs for design {i}"
    with trb.open("rb") as handle:
        meta = pickle.load(handle)
    mapping = list(zip(meta["con_ref_pdb_idx"], meta["con_hal_pdb_idx"]))
    assert mapping and [tuple(x[0]) for x in mapping] == motif, mapping
    generated = backbone_atoms(pdb)
    # Upstream model_runners.py passes sampler.idx_pdb to writepdb, not
    # con_hal_pdb_idx: each designed chain starts at residue 1 and retains
    # the motif input chain letter. Fixed receptor residues retain their
    # input identities. con_hal_idx0 is the corresponding array index.
    written = [
        (ref, (ref[0], offset + 1, ""))
        for ref, offset in zip(meta["con_ref_pdb_idx"], meta["con_hal_idx0"])
    ]
    if fixture_path.stem == "1YCR":
        assert meta["sampled_mask"] == ["B17-23/3-3/B24-29/0", "A25-35/0"]
        assert {key for key in generated if key[0] == "B"} == {
            ("B", i, "", atom)
            for i in range(1, 17)
            for atom in ("N", "CA", "C", "O")
        }
        receptor = [tuple(ref) for ref in meta["receptor_con_ref_pdb_idx"]]
        assert receptor == [("A", i) for i in range(25, 36)]
        written.extend((ref, ref) for ref in receptor)
    rmsd = motif_rmsd(native, generated, written)
    # This is a smoke bound, not a design-quality threshold: final-step model
    # predictions are not re-aligned to the input motif by run_inference.py.
    assert rmsd < 2.0, (rmsd, written)
    assert {key[3] for key in generated} == {"N", "CA", "C", "O"}
    print(f"design {i}: mapped motif, {rmsd:.3f} A backbone RMSD, finite N/CA/C/O, {meta['time']:.2f} seconds; T={meta['config']['diffuser']['T']}")
print(f"PASS: {len(indices)} motif-scaffolded RFdiffusion backbones")
