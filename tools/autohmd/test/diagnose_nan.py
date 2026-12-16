"""Diagnose the NaN that killed autohmd's smoke test (run e7b40d73).

The ladder's heat stage (2_heat.in, the first MD stage) raised
"Particle coordinate is NaN" after the two smoke-scaled minimizations
(--scale 0.001 shrinks maxcyc 10000/20000 -> 10/20 L-BFGS iterations).
Working hypothesis: the smoke scale under-minimizes the tleap system and
the MD stages then diverge; the full protocol's minimizations would not.

Arms, in order, all on AutoHMD's own 8ath_1_100w.pdb fixture (from the
image's /toolshed/test), one preparation shared by all four:
  1. repro-cuda   -- scale 0.001, unmodified, CUDA:  reproduce + trace
  2. repro-cpu    -- same, CPU platform:             precision vs physics
  3. floor500     -- scale 0.001, maxcyc floored at 500: the fix candidate
  4. fullmax      -- scale 0.001, maxcyc kept at 10000/20000: the control
                     for the full-scale (9z5d) regime's minimizations

Every minimization records PE before/after and max|force|; every Langevin
step() call records chunk size, target temperature and PE/KE before/after.
Findings go to $FLYLOFT_OUT/diagnose_nan.json and to stdout.
"""
import argparse
import importlib.machinery
import importlib.util
import json
import math
import os
import re
import time
import traceback

import numpy as np
import openmm
from openmm import unit

CAMP = os.environ["FLYLOFT_CAMPAIGN"]
OUT = os.environ.get("FLYLOFT_OUT") or CAMP
ROOT = os.path.join(CAMP, "autohmd-nan-diag")
FIXTURE = "/toolshed/test/8ath_1_100w.pdb"
REPORT = {"arms": [], "env": {}}


def load_tool():
    loader = importlib.machinery.SourceFileLoader(
        "autohmd_tool", "/usr/local/bin/autohmd")
    spec = importlib.util.spec_from_loader("autohmd_tool", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


autohmd = load_tool()

# ---- instrumentation on the tool's own code paths -------------------------
MINLOG = []
STEPLOG = []
_last_ctx = []
_orig_step = openmm.LangevinMiddleIntegrator.step
_orig_min = openmm.LocalEnergyMinimizer.minimize


class TracedContext(openmm.Context):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        _last_ctx.clear()
        _last_ctx.append(self)


def traced_minimize(context, tolerance=10, maxIterations=0):
    pe0 = context.getState(getEnergy=True).getPotentialEnergy(
        ).value_in_unit(unit.kilojoule_per_mole)
    _orig_min(context, tolerance=tolerance, maxIterations=maxIterations)
    st = context.getState(getEnergy=True, getForces=True)
    f = st.getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole / unit.nanometer)
    rec = {"maxcyc": maxIterations,
           "pe_before_kJ_mol": float(pe0),
           "pe_after_kJ_mol": float(
               st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)),
           "max_abs_force_kJ_mol_nm": float(np.abs(f).max())}
    MINLOG.append(rec)
    print(f"[probe] minimize: {rec}", flush=True)


def _energies(ctx, rec, tag):
    try:
        st = ctx.getState(getEnergy=True)
        rec[f"pe_{tag}"] = float(st.getPotentialEnergy().value_in_unit(
            unit.kilojoule_per_mole))
        rec[f"ke_{tag}"] = float(st.getKineticEnergy().value_in_unit(
            unit.kilojoule_per_mole))
    except Exception as e:  # a NaN context can refuse even this
        rec[f"pe_{tag}"] = f"error: {e}"


def traced_step(self, n):
    ctx = _last_ctx[-1] if _last_ctx else None
    if ctx is not None and ctx.getIntegrator() is not self:
        ctx = None
    rec = {"call": len(STEPLOG), "chunk": n,
           "T_K": float(self.getTemperature())}
    if ctx is not None:
        _energies(ctx, rec, "before")
    STEPLOG.append(rec)
    print(f"[probe] step {rec}", flush=True)
    try:
        _orig_step(self, n)
        rec["ok"] = True
    except Exception as e:
        rec["ok"] = False
        rec["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        if ctx is not None:
            _energies(ctx, rec, "after")


openmm.Context = TracedContext
openmm.LocalEnergyMinimizer.minimize = traced_minimize
openmm.LangevinMiddleIntegrator.step = traced_step


# ---- arm driver -----------------------------------------------------------

def patch_scale(policy):
    """policy(scaled_maxcyc, original_text) -> the maxcyc actually used."""
    orig = autohmd.scale_in_text

    def patched(text, scale):
        scaled = orig(text, scale)
        return re.sub(
            r"(maxcyc\s*=\s*)(\d+)",
            lambda m: m.group(1) + str(policy(int(m.group(2)), text)),
            scaled)

    autohmd.scale_in_text = patched
    return lambda: setattr(autohmd, "scale_in_text", orig)


def read_state(outdir):
    p = os.path.join(outdir, "rep0", "state.json")
    if not os.path.exists(p):
        return None
    st = json.load(open(p))
    return {"stages": {k: {"status": v["status"],
                            "wall_s": v.get("wall_s", 0.0)}
                       for k, v in st["stages"].items()},
            "analyzed": st.get("analyzed", False)}


def arm(name, prepdir, outdir, platform="cuda", policy=None):
    print(f"\n===== arm {name} =====", flush=True)
    MINLOG.clear()
    STEPLOG.clear()
    restore = patch_scale(policy) if policy else None
    t0 = time.time()
    rec = {"name": name, "outdir": outdir, "platform": platform}
    try:
        ns = argparse.Namespace(prepdir=prepdir, outdir=outdir, replicas=1,
                                 only=0, seed=1, scale=0.001,
                                 platform=platform, dry_run=False)
        autohmd.cmd_run(ns)
        rec["outcome"] = "completed"
    except BaseException as e:  # die() raises SystemExit
        rec["outcome"] = "failed"
        rec["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        if restore:
            restore()
    rec["wall_s"] = round(time.time() - t0, 1)
    rec["minimizations"] = list(MINLOG)
    rec["steps"] = list(STEPLOG)
    rec["state"] = read_state(outdir)
    for f in ("summary_r0.tsv", "timing.tsv"):
        p = os.path.join(outdir, "rep0", f)
        if os.path.isfile(p):
            rec[f] = open(p).read()
    REPORT["arms"].append(rec)
    print(f"[probe] arm {name}: {rec['outcome']} in {rec['wall_s']}s "
          f"({len(STEPLOG)} step calls, {len(MINLOG)} minimizations)",
          flush=True)
    return rec


def clean(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else str(o)
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


def main():
    os.makedirs(ROOT, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    REPORT["env"] = {
        "openmm": openmm.__version__,
        "fixture": FIXTURE,
        "gpus": os.popen("nvidia-smi -L 2>/dev/null || echo none").read().strip(),
        "note": "probe for run e7b40d73's heat-stage NaN",
    }
    print(f"[probe] env: {REPORT['env']}", flush=True)

    prepdir = os.path.join(ROOT, "prep8ath")
    if not os.path.exists(os.path.join(prepdir,
                                       "HMR_solvated_system.prmtop")):
        t0 = time.time()
        autohmd.cmd_prepare(argparse.Namespace(
            input=FIXTURE, prepdir=prepdir,
            antibody_chains=None, antigen_chains=None))
        print(f"[probe] prepare took {time.time() - t0:.1f}s", flush=True)
    else:
        print("[probe] reusing existing preparation", flush=True)
    for log in ("tleap.log", "tleap_final.log"):
        p = os.path.join(prepdir, log)
        if os.path.isfile(p):
            print(f"[probe] --- tail of {log} ---", flush=True)
            print("".join(open(p, errors="ignore").readlines()[-25:]),
                  flush=True)

    arm("repro-cuda", prepdir, os.path.join(ROOT, "repro-cuda"),
        platform="cuda")
    arm("repro-cpu", prepdir, os.path.join(ROOT, "repro-cpu"),
        platform="cpu")
    arm("floor500", prepdir, os.path.join(ROOT, "floor500"), platform="cuda",
        policy=lambda scaled, text: max(500, scaled))
    arm("fullmax", prepdir, os.path.join(ROOT, "fullmax"), platform="cuda",
        policy=lambda scaled, text: int(
            re.search(r"maxcyc\s*=\s*(\d+)", text).group(1)))

    with open(os.path.join(OUT, "diagnose_nan.json"), "w") as f:
        json.dump(clean(REPORT), f, indent=1)
    print(f"[probe] wrote {os.path.join(OUT, 'diagnose_nan.json')}",
          flush=True)
    for a in REPORT["arms"]:
        print(f"[probe] RESULT {a['name']}: {a['outcome']} "
              f"{a.get('error', '')}", flush=True)


main()
