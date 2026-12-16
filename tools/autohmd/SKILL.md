---
name: autohmd
description: "Heated Molecular Dynamics (HMD) validation of protein-complex binding poses, AutoHMD's protocol (Souza et al., Bioinformatics 2026, btag757) with the MD engine replaced by OpenMM: `autohmd prepare` runs AutoHMD's exact preparation (pdb2pqr 3.6.1/PROPKA at pH 7.4, pdb-tools, capping, tleap ff19SB + OPC, 12 A octahedral box, 0.15 M ions, hydrogen mass repartitioning) and `autohmd run` its staged ladder (two minimizations, 0-to-310 K heating, water-density equilibration, the 10/1/0.1 kcal/mol/A^2 restrained ladder, then production at 310 K 30 ns, 330 K 12.5 ns, 360 K 12.5 ns, 390 K 15 ns), ending in AutoHMD's own cpptraj iRMSD analysis and plot. Reach for it to test whether a predicted antibody-antigen pose (or any protein-protein pose) is native-like: near-native poses keep their interface under heating, wrong ones dissociate. Not for small molecules, nucleic acids or ligands."
metadata:
  version: 1.0.3
---
# autohmd

Image: `ghcr.io/brineylab/toolshed/autohmd:1.0.3`

AutoHMD (github.com/SFBBGroup/AutoHMD, commit `29df06855d5e00e9852f4235c6f6a4d6c85b3949`, MIT), vendored whole at `/opt/autohmd/AutoHMD`, drives AmberTools preparation and a pmemd.cuda MD ladder through HTCondor. pmemd.cuda's Amber license bars redistribution, so **this image runs the identical protocol on OpenMM 8.6.1 (CUDA, mixed precision) instead** and ships no pmemd at all; every deviation that follows from that substitution is listed under *Gotchas*. The two verbs are the shed's wrapper, `autohmd`: `prepare` reproduces AutoHMD's `prepare_autohMD.sh` command for command, and `run` executes the 14-stage ladder parsed live from the `.in` heredocs of AutoHMD's own `submit/executable.sh` — the stage order, dt, nstlim, restraint masks, temperatures, Langevin friction and Berendsen barostat settings are read from those files, never restated in the wrapper. AutoHMD's own `compactTraj_CalcRmsd.py` and `RMSD_plot.py` finish each replica.

## Commands

```bash
autohmd prepare 8ath_1_100w.pdb prep/
autohmd run prep/ hmd/ --seed 1
autohmd run prep/ hmd/ --only 1 --seed 1
```

**`autohmd prepare <input.pdb> <prepdir> [--antibody-chains H,L] [--antigen-chains A]`.** Any protein complex of two or more chains; the antibody/antigen split only decides the terminal caps (below). With neither flag, chains `H` and `L` are the antibody and the rest the antigen; an input without both needs the flags, covering every chain. AutoHMD's pipeline, in order: drop malformed lines (`awk length >= 26`); insert TER cards at numbering gaps (`fix_gaps_with_ter.py`); renumber and fix insertions (`pdb_reres -1 | pdb_fixinsert`); protonation at pH 7.4 (pdb2pqr 3.6.1, PROPKA, `HIS_CYX_AMBER` naming); standardize (`pdb4amber`); fix TER records; strip hydrogens (`reduce -Trim`); cap termini (`capping.py`: antigen chains ACE + NME, antibody chains NME only — the caps are what AutoHMD's own analysis uses to tell the partners apart); initial tleap (ff19SB, OPC, 12 Å octahedral `solvateOct`, neutralize); 0.15 M ion count (`ion_concentration.py`); final tleap; hydrogen mass repartitioning (`parmed HMassRepartition`). Capping failure is tolerated with a warning, exactly as AutoHMD's `|| true` does; every other step must succeed. A prepared `<prepdir>` holds `HMR_solvated_system.prmtop`, `solvated_system.rst7`, `solvated_system.pdb`, `nowat_system.prmtop`, `nowat_system.rst7` and the intermediate logs; preparing into an already-prepared directory stops.

**`autohmd run <prepdir> <outdir> [--replicas N] [--only R] [--seed S] [--scale F] [--platform auto|cuda|cpu] [--dry-run]`.** The ladder, per replica, into `outdir/rep0`, `rep1`, `rep2` (AutoHMD's HTCondor queue is 3 replicas; `--replicas`/`--only` reshape it):

| # | stage | .in | ensemble | restraint |
| --- | --- | --- | --- | --- |
| 1 | water_min_1 | `1_water_minimization.in` | minimization | `!:WAT` at 1 kcal/mol/Å² |
| 2 | min | `1_part2_system_minimization.in` | minimization | none |
| 3 | heat_2 | `2_heat.in` | NVT, 0→310 K ramp, dt 1 fs | `!:WAT&!@H=` at 100 |
| 4 | water_dens_3 | `3_Water_density.in` | NPT 310 K, dt 1 fs | `!:WAT&!@H=` at 100 |
| 5 | water_soft_4 | `4_Water_densitY_soft.in` | NPT 310 K, dt 1 fs | `!:WAT&!@H=` at 10 |
| 6 | min_5 | `5_2nd_Minimization.in` | minimization | `@N,CA,C,O` at 10 |
| 7 | first_equ_6 | `6_First_equil_10kcalmolA2.in` | NPT 310 K, dt 1 fs | `@N,CA,C,O` at 10 |
| 8 | second_equ_7 | `7_Second_equilibration_1kcalmolA2.in` | NPT 310 K, dt 1 fs | `@N,CA,C,O` at 1 |
| 9 | third_equ_8 | `8_Third_equilibration_01kcalmolA2.in` | NPT 310 K, dt 1 fs | `@N,CA,C,O` at 0.1 |
| 10 | unres_equ_9 | `9_Unrestr_equilibration.in` | NPT 310 K, dt 1 fs | none |
| 11 | mdProd310 | `mdHMR310.in` | NPT 310 K, 7,500,000 steps (30 ns), dt 4 fs | none |
| 12 | mdProd330 | `mdHMR330.in` | NPT 330 K, 3,125,000 steps (12.5 ns), dt 4 fs | none |
| 13 | mdProd360 | `mdHMR360.in` | NPT 360 K, 3,125,000 steps (12.5 ns), dt 4 fs | none |
| 14 | mdProd390 | `mdHMR390.in` | NPT 390 K, 3,750,000 steps (15 ns), dt 4 fs | none |

The `.in` files' comments say "5 ns"; the nstlim values above are what the files actually write and what runs (AutoHMD's comments are stale upstream — deliberately not fixed). The whole ladder is 24,000,000 steps, 76.5 ns of simulation: 6.5 ns of equilibration at dt 1 fs then 70 ns of heated production at dt 4 fs. Cut is 8 Å, PME, Langevin `gamma_ln` 1/ps, Berendsen barostat `pres0` 1 bar `taup` 0.5 ps. Only the four production stages write trajectories (`ntwx` 3125 steps, 12.5 ps a frame, 5,600 frames in total — the count AutoHMD's plot assumes); the ladder then runs AutoHMD's `compactTraj_CalcRmsd.py` (cpptraj: strip water and ions, autoimage, iRMSD of the interface CA atoms — residues with any atom within 8 Å of the partner in the initial structure — against that initial structure, best-fit on the same mask) and `RMSD_plot.py`, and deletes the production DCDs as AutoHMD's `executable.sh` deletes its `.nc` files.

- `--seed S`: replica r uses seed S + r; each stage's integrator seed is derived per stage, so the three replicas of a pose are independent runs of one protocol. Without `--seed` the seeds are random and recorded.
- `--scale F` (0 < F <= 1) shortens the ladder — nstlim, maxcyc, ntwr and the heating ramp's end step — for smoke runs; `ntwx`/`ntpr`/`nscm` stay put, so frames and log rows still appear. **F >= 0.001** keeps every production stage at least one trajectory frame. A scaled maxcyc never drops below 500: the ladder heats and equilibrates right after the minimizations, and MD started from a barely-minimized freshly-tleaped structure diverges (NaN coordinates within the first heating stage) — AutoHMD's own protocol minimizes 10,000 + 20,000 cycles for exactly that reason, and OpenMM's L-BFGS reaches comparable relaxation in a few hundred iterations. Scale 1.0 is above the floor, keeps AutoHMD's full counts and is byte-identical to its `.in` files; state.json refuses to mix scales in one output directory.
- Interrupted runs resume: each stage checkpoints (`ntwr`, floored at 200 steps for smoke scales) and a rerun of the same command continues from the last checkpoint, truncating a torn trajectory frame. Equilibration is resumable too; nothing restarts a stage from zero.
- `--dry-run` writes the ladder's 14 `.in` files (scaled) and does no MD.

## Inputs and outputs

- **In:** a PDB of a protein complex, two or more chains, protein only (the force field has no parameters for ligands or glycans; a heteroatom stops preparation at tleap, naming it).
- **prepare out** (`<prepdir>/`): the five files listed above, plus every intermediate (`tleap.log`, `tleap_final.log`, `parmed.log`, `HIS_CYX.pdb`, ...).
- **run out** (`<outdir>/rep<r>/`):
  - `summary_r<r>.tsv`: per segment (all, and each of mdProd310/330/360/390) the frame count and the iRMSD mean, std and max, in Å;
  - `analysis/iRMSD_r0.dat`: the per-frame iRMSD cpptraj wrote (one row a frame, Å), the numbers `summary` summarizes;
  - `analysis/iRMSD.png`, `analysis/cpptraj_full.in`, `analysis/rep0_noWat_hMD.prmtop`, `analysis/rep0_noWat_hMD.nc` (the compacted, water-free trajectory);
  - `out/<stage>.csv`: per-stage log rows (step, time_ps, potential, kinetic, temperature, volume, density); minimizations log one row;
  - `timing.tsv`: per stage the steps, wall seconds, steps/s and simulated ps; `PROVENANCE.txt`: versions, commit, platform, scale, seeds, `gpu_seconds`, `simulated_ns`, `ns_per_day`;
  - `state.json` and `restart/` (the resume state); `trajectory/*.dcd` until analysis completes, then deleted;
  - the 14 `.in` files the ladder actually ran, as written into the replica directory.

## Compute

One GPU per replica. CUDA 12.9, so an NVIDIA driver R575 or newer.

The full ladder is 24,000,000 steps, 76.5 ns of simulation: 6.5 ns of equilibration at dt 1 fs, then 70 ns of heated production at dt 4 fs (hydrogen masses repartitioned). Every replica's `PROVENANCE.txt` records its measured `ns_per_day` and `gpu_seconds`, and the tool's own test record, `results/autohmd/1.0.3.txt`, holds what the test measured on one NVIDIA B200 at both fixture sizes — AutoHMD's own example `8ath_1_100w.pdb` (392 residues: Fv of 118 + 106, antigen of 168; 248,961 atoms solvated) and barnase-barstar `1brs_AD.pdb` (195 residues, two chains; 103,260 atoms solvated) — including the per-stage steps/s its log prints. Size a full-scale run from those rates: 76.5 ns divided by the measured rate, hours per replica on a B200 at these sizes. Preparation is CPU-only and takes minutes at these sizes; the cpptraj iRMSD analysis and the plot add a few minutes over the ladder's frames.

## Running it

On a laptop, from the directory holding the complex:

```bash
podman run --rm --device nvidia.com/gpu=all -v "$PWD":/work -w /work \
  ghcr.io/brineylab/toolshed/autohmd:1.0.3 autohmd prepare 8ath_1_100w.pdb prep/
podman run --rm --device nvidia.com/gpu=all -v "$PWD":/work -w /work \
  ghcr.io/brineylab/toolshed/autohmd:1.0.3 autohmd run prep/ hmd/ --seed 1
```

On a Slurm cluster with pyxis. The full ladder is hours (see Compute); the same line resumes a preempted run from its checkpoint:

```bash
srun --gres=gpu:1 --time=12:00:00 --container-image=ghcr.io#brineylab/toolshed/autohmd:1.0.3 \
  --container-mounts="$PWD":/work --container-workdir=/work \
  autohmd run prep/ hmd/ --seed 1
```

## Gotchas

- **The engine substitution, in full.** Everything AutoHMD does is kept; only the MD engine differs, and with it:
  - pmemd.cuda's Langevin (`ntt=3`, `gamma_ln` 1/ps) runs as OpenMM's `LangevinMiddleIntegrator` at the same temperature, friction and dt. OpenMM's integrator uses the BAOAB ("middle") splitting; pmemd's uses its own. Same thermostat strength, different (both standard) discretizations.
  - The two minimizations run OpenMM's `LocalEnergyMinimizer` (L-BFGS) instead of AMBER's steepest-descent + conjugate-gradient pair, to the same `maxcyc` and under the same restraints; the three minimization stages carry no thermostat keys, so their integrator is a placeholder that is never stepped.
  - The Berendsen barostat (`barostat=1`, `ntp=1`, `pres0` 1 bar, `taup` 0.5 ps) is reproduced host-side with AMBER's `ew_pscale` formula: every 25 steps the box and every molecule's center of mass scale by mu, computed from water's compressibility (44.6e-6 bar^-1) over the 25-step batch, and the restraint references scale with them (AMBER's pressure scaling moves `rcrd` too). AMBER applies its scaling every step; batching to every 25 steps is this tool's one barostat deviation, made to keep the coupling off the GPU kernel's critical path. A mu outside [0.9, 1.1] is skipped rather than applied. OpenMM's `State` exposes no pressure, so the coupling's pressure comes from an inert (frequency-0) `MonteCarloBarostat` kept in the system for its `computeCurrentPressure` — the molecular virial, AMBER's own measure (it never scales anything itself).
  - Positional restraints (`ntr=1`) are `CustomExternalForce` with AMBER's convention E = wt·|r−r0|² (no ½; wt in kcal/mol/Å² converted to kJ/mol/nm²), the mask resolved with parmed's `AmberMask`, the references the stage's input coordinates. The squared distance is `periodicdistance(x, y, z, x0, y0, z0)^2`, not the raw difference: on a periodic system the CUDA platform evaluates custom forces on *wrapped* copies of the coordinates (openmm/openmm#5217; the CPU platform does not), and tleap's `solvateOct` coordinates are largely outside the primary cell — a raw `(x-x0)` then reads as a full box vector for those atoms, which is how this tool's first smoke runs died (+7.5e7 kJ/mol of restraint energy at t=0 with references equal to the positions, NaN within 250 steps). `periodicdistance` is OpenMM's documented form for periodic systems and gives AMBER's restraint for every image; the physics is unchanged.
  - Trajectories are DCD, not AMBER NetCDF; cpptraj reads both, and AutoHMD's analysis is unchanged. Restarts are OpenMM checkpoints plus per-stage boundary states (positions, velocities, box in npz), not AMBER `.rst` files; `irest`/`tempi` are honored, and heating from 0 K starts from zero velocities as `tempi=0.0` says.
  - `ig=-1` (AMBER's per-run random seed) becomes per-stage seeds derived from the replica seed, recorded in `state.json` and `PROVENANCE.txt`.
- **iRMSD is against the input pose, not a native structure** — AutoHMD's criterion is stability under heating, so it needs no reference. The interface is defined in the initial structure (any atom within 8 Å of the partner) and its CA atoms are best-fit; the mean-iRMSD cutoff the paper derives (2.52 Å, high-quality-vs-incorrect, 90% accuracy) and the std-iRMSD cutoff at the acceptable-versus-incorrect boundary (1.14 Å) are applied by you, downstream, not by this tool.
- `RMSD_plot.py` hardcodes 5,600 frames over 70 ns; at `--scale` below 1 the PNG's time axis is stretched (the dat file is frame-indexed and correct). Its vertical lines sit at 30/42.5/55 ns, the stage boundaries.
- The partners are told apart by their caps: fragments starting with ACE are antigen, the two NME-only fragments are antibody. `prepare`'s role flags exist to keep that true for non-antibody inputs; an uncapped input (capping failed, warned) makes AutoHMD's analysis see no antigen and fail — rerun `prepare`, do not push on.
- `1brs_AD.pdb`, the test's second fixture, crosses the path 8ath cannot: a two-chain complex with no `H`/`L` chains, which needs the role flags. 8ath itself is the size the tool takes seriously (248,961 atoms); the test runs both at `--scale 0.001`, the smallest scale that still writes a frame from every production temperature. 8ath's leg runs through the wrapper's own `cmd_run()` via `test/diagnose_heat.py`, which patches OpenMM to log every minimization (iterations, PE, max|force|) and every step chunk (target T, PE, KE) into `hmd8ath/diagnose_heat.json` — the energy trace a divergence needs — and, before `heat_2` first steps, probes the state that stage opens with: the boundary handoff from stage `min`, what the restraint masks really select, heat_2's potential energy split into physical and restraint contributions (plus no-restraint, no-CMM-remover, bare and CPU-platform variants), and stage 1's restraint energy. The tool's first two smoke runs died in `heat_2` with NaN coordinates and a first-chunk PE of +71e6 kJ/mol: the CUDA platform's wrapped-coordinate evaluation of the raw-difference restraint form (see Gotchas), fixed by the `periodicdistance` expression in 1.0.2 — the test refuses to pass while that static jump reproduces, so the bug cannot return unnoticed. The hooks are diagnostics only and cannot fail the ladder. The test kills 1brs's ladder mid-MD (polling `state.json` for an inflight stage, then SIGTERM) to exercise the resume (checkpoint restore, torn-DCD truncation) before finishing it; it also checks the extracted `.in` files byte-match the pinned fixtures, that a scaled run's maxcyc stays at the 500 floor, and that a rerun of a finished replica changes nothing.
- The ladder runs at two timesteps by AutoHMD's own files: dt 1 fs through equilibration, dt 4 fs (hydrogen mass repartitioned) in production. The 4 fs claim in the paper covers production only.
- One replica is one process on one GPU; replicas are separate directories, so any number can share a node's GPUs. Nothing in the wrapper parallelizes within a replica.
- Preparation is CPU-only and needs no GPU (`--platform cpu` for the ladder on a CPU-only host is ~1 ns/day at this size — a full ladder on CPU is not practical).
- No ligands, glycans, nucleic acids or non-standard residues: tleap stops on the first one, naming it. Metal ions in the input are dropped with the solvent definition only if named WAT/Na+/Cl- etc.; anything else stops tleap.
- The tool writes only under the directories it is given. AutoHMD's HTCondor layer, its `additional_analysis/` PLIP scripts, and its Zenodo trajectory dataset are not in the image.
- Licenses, all in the image at `/opt/licenses/`: AutoHMD MIT (the vendored tree, at `/opt/autohmd/AutoHMD`, is upstream's at the pinned commit); AmberTools 24.8 GPL-3.0-or-later AND LGPL-3.0-or-later AND BSD-3-Clause AND MIT (conda-forge build; **no pmemd of any kind ships**, only AmberTools); OpenMM MIT (API, CPU) with LGPL CUDA/OpenCL platforms; pdb2pqr BSD-3-Clause; propka Apache-2.0; pdb-tools Apache-2.0; biopython's and matplotlib's licenses in the env's dist-info. The AmberTools conda package is the redistributable subset — this tool exists because pmemd.cuda is not.
- The wrapper runs under `python3 -I`; a caller's `PYTHONPATH` or user site-packages never replace what the image tested.
