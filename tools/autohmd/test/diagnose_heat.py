#!/usr/bin/env python3
"""The diagnostic 8ath leg of autohmd's test.

Both smoke attempts (runs e7b40d73, 79f67ccd) died in the ladder's first
MD stage (2_heat.in, "heat_2") with "Particle coordinate is NaN", and the
energy trace of 79f67ccd pinned the departure point exactly: stage "min"
minimizes to PE = -3,711,390 kJ/mol, and heat_2's FIRST dynamics chunk
reads PE = +71,379,970 kJ/mol with KE = 0 -- before a single integration
step, in a context whose positions, box and (by static analysis) forces
should be identical to stage min's end state.  Static analysis cannot
produce that number, so this leg measures which of the "cannot"s is false
while running the same smoke ladder as before, through the wrapper's own
cmd_run().  Run 9fa0600a's probe reproduced the jump in isolation
(restraint component +7.5e7 kJ/mol where the force object's references
matched the positions exactly) and the cause is now known: on a periodic
system the CUDA platform evaluates CustomExternalForce on wrapped copies
of the coordinates (openmm/openmm#5217; the CPU platform does not), and
tleap's solvateOct coordinates are largely outside the primary cell, so
the raw-difference restraint read as a full box vector for those atoms.
The wrapper and this leg's rebuild now use periodicdistance(), the form
OpenMM's own docs prescribe for periodic systems, and this probe stays as
the regression guard: heat_2 must open at a sane potential energy, equal
within noise on CUDA and CPU, or the test fails with the findings printed.

  1. handoff  -- min.boundary.npz (what heat_2 loads) against the arrays
     stage min's context actually held when save_boundary() wrote them
     (captured by wrapping save_boundary);
  2. mask     -- what pmd.amber.AmberMask really selects for heat_2's
     '!:WAT&!@H=' and stage 1's '!:WAT' (count, residue names, water
     fraction, length vs the system's atom count);
  3. physics  -- heat_2's system rebuilt exactly as run_stage builds it
     (the only delta: the restraint sits in force group 1 so the state
     query can split PE into physical + restraint), plus variants with
     the restraint / CMMotionRemover removed and a bare createSystem,
     the same reads at the *captured* (pre-npz) positions, and the full
     construction once on the CPU platform (precision vs logic);
  4. stage-1  -- water_min_1's system rebuilt (k=1.0 kcal/A^2, mask
     '!:WAT', refs = the rst7) evaluated at water_min_1's boundary: the
     +519,023 kJ/mol restraint-energy inference from the 79f67ccd trace
     (stage2 pe_before - stage1 pe_after), checked directly;
  5. dynamic  -- only if the static PE at heat_2's start is sane: run the
     real heat_2 (and the rest of the ladder) with a per-chunk PE/KE
     trace and first-chunk position readback, so a NaN that needs
     integration to appear still leaves a trace of the step it left at.

The hooks are diagnostics: a logging failure can never fail the ladder,
and a probe that cannot run fails open (the real stage runs as before).
The one deliberate failure is a probe that reproduces the static jump --
the tool is broken and the test must say so, with the findings printed.

The trace and findings go to stdout and, in full, to
<outdir>/diagnose_heat.json.  Exit 0 iff the ladder completed.
"""
import argparse
import importlib.machinery
import importlib.util
import json
import math
import os
import sys
import time
import traceback
from collections import Counter

import numpy as np
import openmm
import parmed as pmd
from openmm import (Context, CMMotionRemover, CustomExternalForce,
                    LangevinMiddleIntegrator, Platform, unit)
from openmm.app import AmberInpcrdFile, HBonds, PME

SCALE = 0.001  # run.sh's smoke scale

# run 79f67ccd's instrumented trace, for side-by-side in the report
TRACE_79F = {"stage1_pe_before": -2062491.7084624395,
             "stage1_pe_after": -2998631.428226359,
             "stage2_pe_before": -3517654.192272626,
             "stage2_pe_after": -3711390.4150782526,
             "heat2_first_chunk_pe_before": 71379970.04526885}

TRACE = {"openmm": openmm.__version__, "hooks_attached": [],
         "minimizations": [], "steps": [], "captures": {}, "probe": {}}
CAPTURE_ARRAYS = {}  # the boundary arrays; TRACE holds scalars only
BOUNDARY = {}        # heat_2's start arrays, for the step hook's readback


def log(msg):
    print(f"[diag] {msg}", flush=True)


def load_tool(path="/usr/local/bin/autohmd"):
    """The installed wrapper as a module (it is a python file, not a package)."""
    loader = importlib.machinery.SourceFileLoader("autohmd_tool", path)
    spec = importlib.util.spec_from_loader("autohmd_tool", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


tool = load_tool()
HEREDOCS = tool.extract_in_files()
PARAMS = {name: tool.parse_in_file(tool.scale_in_text(HEREDOCS[infile], SCALE))
          for name, infile, _ in tool.STAGES}


class HaltAfterProbe(Exception):
    pass


# ---------------------------------------------------------------------------
# hooks: every one guarded, none can fail the ladder by logging

_orig_minimize = openmm.LocalEnergyMinimizer.minimize
_orig_step = openmm.LangevinMiddleIntegrator.step
_orig_save_boundary = tool.save_boundary
_orig_run_stage = tool.run_stage


def traced_minimize(context, tolerance=10, maxIterations=0):
    rec = {"maxIterations": int(maxIterations)}
    t0 = time.perf_counter()
    try:
        rec["pe_before_kJ_mol"], rec["ke_before_kJ_mol"] = _pe_ke(context)
    except Exception as e:  # a half-built context must not kill the stage
        rec["pe_before_kJ_mol"] = f"unreadable: {type(e).__name__}"
    _orig_minimize(context, tolerance=tolerance, maxIterations=maxIterations)
    try:
        s = context.getState(getEnergy=True, getForces=True)
        rec["pe_after_kJ_mol"] = s.getPotentialEnergy().value_in_unit(
            unit.kilojoule_per_mole)
        rec["max_abs_force_kJ_mol_nm"] = float(np.abs(
            s.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer)).max())
        rec["wall_s"] = round(time.perf_counter() - t0, 2)
        TRACE["minimizations"].append(rec)
        log(f"minimize: {rec}")
    except Exception as e:
        log(f"minimize logging failed: {type(e).__name__}: {e}")


def _pe_ke(context):
    s = context.getState(getEnergy=True)
    return (s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            s.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole))


def capturing_save_boundary(rep, name, state, natoms):
    try:
        pos = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        box = tool.box_to_nm(state.getPeriodicBoxVectors())
        try:
            pe = state.getPotentialEnergy().value_in_unit(
                unit.kilojoule_per_mole)
        except Exception:
            pe = None
        CAPTURE_ARRAYS[name] = {"positions": pos, "box": box}
        TRACE["captures"][name] = {"pe_kJ_mol": pe, "natoms": natoms}
        log(f"captured {name}'s boundary: pe={pe} kJ/mol, natoms={natoms}")
    except Exception as e:
        log(f"WARNING: boundary capture of {name} failed: "
            f"{type(e).__name__}: {e}")
    return _orig_save_boundary(rep, name, state, natoms)


REGISTRY = []


def hooked_step(self, n):
    ctx = None
    for c in reversed(REGISTRY):
        try:
            if c.getIntegrator() is self:
                ctx = c
                break
        except Exception:
            pass
    rec = {"call": len(TRACE["steps"]), "chunk": int(n),
           "T_K": float(self.getTemperature().value_in_unit(unit.kelvin))}
    if ctx is not None:
        try:
            rec["pe_before_kJ_mol"], rec["ke_before_kJ_mol"] = _pe_ke(ctx)
        except Exception as e:
            rec["pe_before_kJ_mol"] = f"unreadable: {type(e).__name__}"
        if rec["call"] == 0:  # the real path's first chunk, fully dumped
            try:
                stp = ctx.getState(getPositions=True)
                pos = stp.getPositions(asNumpy=True).value_in_unit(
                    unit.nanometer)
                box = tool.box_to_nm(stp.getPeriodicBoxVectors())
                fc = {"box_nm": box.tolist(),
                      "pos_finite": bool(np.isfinite(pos).all()),
                      "pos_min": float(np.nanmin(pos)),
                      "pos_max": float(np.nanmax(pos))}
                if pos.shape == BOUNDARY["positions"].shape:
                    fc["max_abs_dpos_vs_boundary_nm"] = float(np.abs(
                        pos - BOUNDARY["positions"]).max())
                try:
                    fc["forces"] = [f.getName()
                                    for f in ctx.getSystem().getForces()]
                except Exception:
                    pass
                rec["first_chunk"] = fc
            except Exception as e:
                rec["first_chunk"] = {"error": f"{type(e).__name__}: {e}"}
    TRACE["steps"].append(rec)
    if rec["call"] % 100 == 0:
        log(f"step: {rec}")
    try:
        _orig_step(self, n)
        rec["ok"] = True
    except BaseException as e:
        rec["ok"] = False
        rec["error"] = f"{type(e).__name__}: {e}"
        log(f"step FAILED: {rec}")
        raise
    finally:
        if ctx is not None:
            try:
                rec["pe_after_kJ_mol"], rec["ke_after_kJ_mol"] = _pe_ke(ctx)
            except Exception as e:
                rec["after_unreadable"] = f"{type(e).__name__}: {e}"


class TracedContext(openmm.Context):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        REGISTRY.append(self)


# ---------------------------------------------------------------------------
# heat_2's system, built exactly as run_stage builds it (plus toggles)

def build_system(bundle, p, refs, with_cmr=True, with_restraint=True,
                 restraint_group=None):
    """run_stage's construction verbatim: createSystem(PME, 8 A, HBonds,
    rigidWater, no CMMotion removal) + CMMotionRemover(nscm) + the AmberMask
    restraint with references `refs`.  The only deltas from the real thing
    are the two toggles and the optional force group on the restraint
    (groups never change physics)."""
    system = bundle["prmtop"].createSystem(
        nonbondedMethod=PME, nonbondedCutoff=8 * unit.angstrom,
        constraints=HBonds, rigidWater=True, removeCMMotion=False)
    if with_cmr and p["nscm"]:
        system.addForce(CMMotionRemover(p["nscm"]))
    force, ref_atoms = None, None
    if with_restraint and p["ntr"] == 1 and p["restraintmask"]:
        sel = np.array(pmd.amber.AmberMask(
            bundle["structure"], p["restraintmask"]).Selection(), dtype=bool)
        ref_atoms = np.flatnonzero(sel)
        if ref_atoms.size == 0:
            raise RuntimeError(f"mask {p['restraintmask']!r} selects nothing")
        force = CustomExternalForce(
            "k*periodicdistance(x, y, z, x0, y0, z0)^2")
        force.addGlobalParameter("k", p["restraint_wt"] * tool.KCAL_A2_TO_KJ_NM2)
        for pn in ("x0", "y0", "z0"):
            force.addPerParticleParameter(pn)
        for g in ref_atoms:  # reference: the stage's input coordinates
            force.addParticle(int(g), refs[g].tolist())
        if restraint_group is not None:
            force.setForceGroup(restraint_group)
        system.addForce(force)
    return system, force, ref_atoms


def make_context(system, bundle, positions, box, seed, temp0=310.0,
                 gamma=1.0, dt=0.001, tol=1e-5, platform=None, props=None):
    integrator = LangevinMiddleIntegrator(temp0 * unit.kelvin,
                                          gamma / unit.picosecond,
                                          dt * unit.picoseconds)
    integrator.setConstraintTolerance(tol)
    integrator.setRandomNumberSeed(seed)
    context = Context(system, integrator,
                      platform or bundle["platform"],
                      props if props is not None else bundle["props"])
    context.setPeriodicBoxVectors(*tool.vecs_from_nm(box))
    context.setPositions(positions)
    context.setVelocities(np.zeros((system.getNumParticles(), 3)))
    return context, integrator


def pe_of(context, groups=None):
    kw = {"getEnergy": True}
    if groups is not None:
        kw["groups"] = groups
    return context.getState(**kw).getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole)


# ---------------------------------------------------------------------------
# the probe that runs instead of heat_2

def mask_info(structure, mask):
    info = {"mask": mask}
    try:
        sel = np.array(pmd.amber.AmberMask(structure, mask).Selection(),
                       dtype=bool)
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
        return info
    info["len_selection"] = int(sel.size)
    idx = np.flatnonzero(sel)
    info["n_selected"] = int(idx.size)
    if idx.size:
        res = Counter(structure.atoms[int(i)].residue.name for i in idx)
        info["selected_residues_top"] = res.most_common(8)
        info["n_selected_water_atoms"] = int(res.get("WAT", 0)
                                             + res.get("HOH", 0))
        info["first_last_selected"] = [int(idx[0]), int(idx[-1])]
    return info


def probe_heat2(rep, p, bundle):
    R = TRACE["probe"]
    start = bundle["starts"]["heat_2"]
    BOUNDARY["positions"] = start["positions"]
    BOUNDARY["box"] = start["box"]
    cap = CAPTURE_ARRAYS.get("min")
    cap_pe = TRACE["captures"].get("min", {}).get("pe_kJ_mol")

    R["params"] = dict(p)
    R["natoms_structure"] = len(bundle["structure"].atoms)
    log(f"heat_2 params: {p}")
    log(f"natoms(structure)={R['natoms_structure']}")

    # -- 1. handoff: what heat_2 loads vs what stage min held -------------
    H = R["handoff"] = {}
    Pnpz, Bnpz = start["positions"], start["box"]
    H["npz_shape"], H["npz_dtype"] = list(Pnpz.shape), str(Pnpz.dtype)
    H["npz_finite"] = bool(np.isfinite(Pnpz).all())
    H["box_volume_nm3"] = float(abs(np.linalg.det(Bnpz)))
    H["pos_range_nm"] = [float(Pnpz.min()), float(Pnpz.max())]
    frac = Pnpz @ np.linalg.inv(Bnpz)
    H["atoms_outside_primary_box"] = int(
        ((frac < 0) | (frac >= 1)).any(axis=1).sum())
    if cap is None:
        H["error"] = "no capture of stage 'min'"
    else:
        Pctx, Bctx = cap["positions"], cap["box"]
        H["stage_min_end_pe_kJ_mol"] = cap_pe
        H["ctx_shape"], H["ctx_dtype"] = list(Pctx.shape), str(Pctx.dtype)
        if Pnpz.shape == Pctx.shape:
            H["max_abs_dpos_nm"] = float(np.abs(Pnpz - Pctx).max())
            H["max_abs_dbox"] = float(np.abs(Bnpz - Bctx).max())
    log(f"handoff: {json.dumps(H, default=str)}")

    # -- 2. the restraint masks -------------------------------------------
    R["mask_heat2"] = mask_info(bundle["structure"], p["restraintmask"])
    R["mask_stage1"] = mask_info(bundle["structure"],
                                 PARAMS["water_min_1"]["restraintmask"])
    log(f"mask heat_2: {json.dumps(R['mask_heat2'], default=str)}")
    log(f"mask stage1: {json.dumps(R['mask_stage1'], default=str)}")

    # -- 3. physics at heat_2's start --------------------------------------
    phy = R["physics"] = {}
    system_full, force, ref_atoms = build_system(
        bundle, p, start["positions"], True, True, restraint_group=1)
    R["n_particles"] = system_full.getNumParticles()
    R["n_constraints"] = system_full.getNumConstraints()
    ctx, integ = make_context(system_full, bundle, start["positions"],
                              start["box"], bundle["stage_seeds"][2],
                              p["temp0"], p["gamma_ln"], p["dt"], p["tol"])
    phy["pe_full_total_kJ_mol"] = pe_of(ctx)
    phy["pe_full_phys_kJ_mol"] = pe_of(ctx, groups=1)    # group 0: createSystem
    phy["pe_full_rest_kJ_mol"] = pe_of(ctx, groups=2)    # group 1: restraint
    back = ctx.getState(getPositions=True).getPositions(asNumpy=True)
    back = back.value_in_unit(unit.nanometer)
    phy["readback_max_abs_dpos_nm"] = float(
        np.abs(back - start["positions"]).max())
    phy["readback_finite"] = bool(np.isfinite(back).all())
    if force is not None:
        phy["restraint_k_kJ_mol_nm2"] = p["restraint_wt"] * tool.KCAL_A2_TO_KJ_NM2
        phy["restraint_n_particles"] = force.getNumParticles()
        worst = 0.0
        for i in range(force.getNumParticles()):
            g, prm = force.getParticleParameters(i)
            worst = max(worst, float(np.abs(
                np.array([float(x) for x in prm])
                - start["positions"][int(g)]).max()))
        phy["restraint_ref_max_abs_dr_nm"] = worst
    log(f"physics(full, CUDA): {json.dumps(phy, default=str)}")
    del ctx, integ

    for name, (cmr, res) in {"no_restraint": (True, False),
                             "no_cmr": (False, True),
                             "bare": (False, False)}.items():
        system_v, _, _ = build_system(bundle, p, start["positions"], cmr, res)
        ctx_v, integ_v = make_context(system_v, bundle, start["positions"],
                                      start["box"], bundle["stage_seeds"][2],
                                      p["temp0"], p["gamma_ln"], p["dt"],
                                      p["tol"])
        phy[f"pe_{name}_kJ_mol"] = pe_of(ctx_v)
        log(f"physics({name}): {phy[f'pe_{name}_kJ_mol']:.6g} kJ/mol")
        del ctx_v, integ_v, system_v

    if cap is not None and cap["positions"].shape == start["positions"].shape:
        system_c, _, _ = build_system(bundle, p, cap["positions"],
                                      False, False)
        ctx_c, integ_c = make_context(system_c, bundle, cap["positions"],
                                       cap["box"], bundle["stage_seeds"][2],
                                       p["temp0"], p["gamma_ln"], p["dt"],
                                       p["tol"])
        phy["pe_bare_at_captured_kJ_mol"] = pe_of(ctx_c)
        log(f"physics(bare at captured): "
            f"{phy['pe_bare_at_captured_kJ_mol']:.6g} kJ/mol")
        del ctx_c, integ_c, system_c

    try:  # the full construction once on CPU: precision vs logic
        cpu = Platform.getPlatformByName("CPU")
        system_cpu, _, _ = build_system(bundle, p, start["positions"],
                                        True, True)
        ctx_cpu, integ_cpu = make_context(
            system_cpu, bundle, start["positions"], start["box"],
            bundle["stage_seeds"][2], p["temp0"], p["gamma_ln"], p["dt"],
            p["tol"], platform=cpu, props={})
        phy["pe_full_total_cpu_kJ_mol"] = pe_of(ctx_cpu)
        log(f"physics(full, CPU): {phy['pe_full_total_cpu_kJ_mol']:.6g} kJ/mol")
        del ctx_cpu, integ_cpu, system_cpu
    except Exception as e:
        phy["cpu_read_error"] = f"{type(e).__name__}: {e}"

    # -- 4. stage 1's restraint, the +519,023 kJ/mol inference -------------
    s1 = R["stage1_check"] = {}
    p1 = PARAMS["water_min_1"]
    crd = AmberInpcrdFile(os.path.join(rep, "solvated_system.rst7"))
    P0 = crd.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    z1 = tool.load_npz(os.path.join(rep, "restart",
                                    "water_min_1.boundary.npz"))
    system1, force1, _ = build_system(bundle, p1, P0, False, True,
                                      restraint_group=1)
    ctx1, integ1 = make_context(system1, bundle, z1["positions"], z1["box"],
                                bundle["stage_seeds"][0])
    s1["pe_total_kJ_mol"] = pe_of(ctx1)
    s1["pe_phys_kJ_mol"] = pe_of(ctx1, groups=1)
    s1["pe_rest_kJ_mol"] = pe_of(ctx1, groups=2)
    # stage 1's end PE carries its restraint; stage 2 (ntr=0) starts from
    # the same positions without one, so the difference IS the restraint
    # energy at that boundary: +519,023 kJ/mol in the 79f67ccd trace
    s1["trace_predicted_pe_phys"] = TRACE_79F["stage2_pe_before"]
    s1["trace_predicted_pe_rest"] = (TRACE_79F["stage1_pe_after"]
                                     - TRACE_79F["stage2_pe_before"])
    log(f"stage1 rebuild at water_min_1 boundary: {json.dumps(s1)}")
    del ctx1, integ1, system1

    # -- verdict ------------------------------------------------------------
    pe0 = phy.get("pe_full_total_kJ_mol", float("nan"))
    ref_pe = cap_pe or TRACE_79F["stage2_pe_after"]
    R["delta_full_minus_stage_min_end_kJ_mol"] = pe0 - ref_pe
    if not math.isfinite(pe0) or pe0 - ref_pe > 1e6:
        R["verdict"] = "static-jump"
        R["verdict_detail"] = (
            f"heat_2's context opens at PE={pe0:.6g} kJ/mol vs stage min's "
            f"end {ref_pe:.6g}: the physics rows above say which force "
            "carries the jump")
    else:
        R["verdict"] = "static-clean"
        R["verdict_detail"] = (
            f"heat_2 opens at a sane PE ({pe0:.6g} kJ/mol); letting the "
            "real stage run with the step hook")
    log(f"VERDICT: {R['verdict']} -- {R['verdict_detail']}")


def patched_run_stage(rep, idx, p, traj, bundle):
    if idx == 2:  # heat_2: probe instead of running, then decide
        try:
            probe_heat2(rep, p, bundle)
        except Exception as e:  # fail open: the real stage runs as before
            TRACE["probe"]["probe_error"] = f"{type(e).__name__}: {e}"
            log(f"WARNING: the probe itself failed ({type(e).__name__}: {e}); "
                "running heat_2 unprobed")
            traceback.print_exc()
        else:
            if TRACE["probe"].get("verdict") == "static-jump":
                raise HaltAfterProbe(TRACE["probe"]["verdict_detail"])
    return _orig_run_stage(rep, idx, p, traj, bundle)


# ---------------------------------------------------------------------------

def attach():
    """Attach the hooks; reports what attached. Never raises."""
    try:
        openmm.Context = TracedContext  # the wrapper calls mm.Context(...)
        TRACE["hooks_attached"].append("context")
    except Exception as e:
        log(f"Context hook failed: {type(e).__name__}: {e}")
    try:
        openmm.LocalEnergyMinimizer.minimize = traced_minimize
        TRACE["hooks_attached"].append("minimize")
    except Exception as e:
        log(f"minimize hook failed: {type(e).__name__}: {e}")
    try:
        openmm.LangevinMiddleIntegrator.step = hooked_step
        TRACE["hooks_attached"].append("step")
    except Exception as e:
        log(f"step hook failed: {type(e).__name__}: {e}")
    try:
        tool.save_boundary = capturing_save_boundary
        TRACE["hooks_attached"].append("save_boundary")
    except Exception as e:
        log(f"save_boundary hook failed: {type(e).__name__}: {e}")
    try:
        tool.run_stage = patched_run_stage
        TRACE["hooks_attached"].append("run_stage")
    except Exception as e:
        log(f"run_stage hook failed: {type(e).__name__}: {e}")
    if len(TRACE["hooks_attached"]) < 5:
        log("WARNING: instrumentation incomplete; the ladder still runs, "
            "but a failure would leave less of a trace")


def print_findings():
    R = TRACE["probe"]
    print("\n" + "=" * 72 + "\nFINDINGS (autohmd heat_2 diagnostic)\n" + "=" * 72,
          flush=True)
    for m in ("handoff", "mask_heat2", "mask_stage1", "physics",
              "stage1_check"):
        print(f"\n[{m}] {json.dumps(R.get(m), default=str, indent=1)}",
              flush=True)
    print(f"\n[verdict] {R.get('verdict')}: {R.get('verdict_detail')}",
          flush=True)
    print(f"\n[trace_79f67ccd] {json.dumps(TRACE_79F)}", flush=True)


def main():
    ap = argparse.ArgumentParser(
        description="autohmd's smoke ladder with the heat_2 diagnostic")
    ap.add_argument("prepdir", help="directory `autohmd prepare` wrote")
    ap.add_argument("outdir", help="output directory (rep0/ is created)")
    ap.add_argument("--platform", default="cuda", choices=["auto", "cuda", "cpu"])
    a = ap.parse_args()

    attach()
    ns = argparse.Namespace(prepdir=a.prepdir, outdir=a.outdir, replicas=1,
                           only=0, seed=1, scale=SCALE,
                           platform=a.platform, dry_run=False)
    t0 = time.time()
    status = 1
    try:
        tool.cmd_run(ns)
        status = 0
        log("ladder completed")
    except HaltAfterProbe as e:  # the probe reproduced the static jump
        TRACE["error"] = f"HaltAfterProbe: {e}"
        log(f"halted before heat_2 could run on a broken start state: {e}")
    except BaseException as e:  # die() raises SystemExit; NaN raises OpenMM's
        TRACE["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
        log("last minimizations: "
            + json.dumps(TRACE["minimizations"][-3:], default=str))
        log("last steps: " + json.dumps(TRACE["steps"][-40:], default=str))
    finally:
        TRACE["wall_s"] = round(time.time() - t0, 1)
        try:
            os.makedirs(a.outdir, exist_ok=True)
            path = os.path.join(a.outdir, "diagnose_heat.json")
            with open(path, "w") as f:
                json.dump(TRACE, f, indent=1, default=str)
            log(f"wrote {path}: {len(TRACE['minimizations'])} minimizations, "
                f"{len(TRACE['steps'])} step chunks, {TRACE['wall_s']}s")
        except Exception as e:
            log(f"could not write diagnose_heat.json: {type(e).__name__}: {e}")
    print_findings()
    sys.exit(status)


main()
