#!/usr/bin/env python3
"""The instrumented 8ath leg of autohmd's test.

Runs the smoke ladder through the installed wrapper's own cmd_run() with
OpenMM patched to record what each stage actually does: every minimization's
iteration count, potential energy before/after and max|force| after, and
every Langevin step chunk's target temperature and PE/KE before/after.
That is the trace the first smoke attempt (which died in 2_heat with
"Particle coordinate is NaN" and left nothing but the stage name) needed;
if this leg ever fails again, instrumented.json says exactly where the
energies left the rails.

The hooks are diagnostics only: every one is guarded so a logging failure
can never fail the ladder, and if a hook cannot attach at all the leg still
runs uninstrumented -- run.sh's own .in-file checks carry the maxcyc floor's
correctness.  The trace goes to stdout (sampled) and, in full, to
<outdir>/instrumented.json.

Exit status: 0 iff the ladder completed.
"""
import argparse
import importlib.machinery
import importlib.util
import json
import os
import sys
import time
import traceback

import numpy as np
import openmm
from openmm import unit

SCALE = 0.001  # run.sh's smoke scale


def log(msg):
    print(f"[instr] {msg}", flush=True)


def load_tool(path="/usr/local/bin/autohmd"):
    """The installed wrapper as a module (it is a python file, not a package)."""
    loader = importlib.machinery.SourceFileLoader("autohmd_tool", path)
    spec = importlib.util.spec_from_loader("autohmd_tool", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


TRACE = {"openmm": openmm.__version__, "hooks_attached": [],
         "minimizations": [], "steps": []}
LAST_CONTEXT = []


class TracedContext(openmm.Context):
    """Registers the newest Context so the step hook can read its state."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        LAST_CONTEXT[:] = [self]


def _pe_ke(context):
    s = context.getState(getEnergy=True)
    return (s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            s.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole))


_orig_minimize = openmm.LocalEnergyMinimizer.minimize
_orig_step = openmm.LangevinMiddleIntegrator.step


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


def traced_step(self, n):
    rec = {"call": len(TRACE["steps"]), "chunk": int(n),
           "T_K": self.getTemperature().value_in_unit(unit.kelvin)}
    ctx = None
    try:
        if LAST_CONTEXT and LAST_CONTEXT[0].getIntegrator() is self:
            ctx = LAST_CONTEXT[0]
            rec["pe_before_kJ_mol"], rec["ke_before_kJ_mol"] = _pe_ke(ctx)
    except Exception:
        ctx = None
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
        try:
            if ctx is not None:
                rec["pe_after_kJ_mol"], rec["ke_after_kJ_mol"] = _pe_ke(ctx)
        except Exception as e:
            rec["after_unreadable"] = f"{type(e).__name__}: {e}"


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
        openmm.LangevinMiddleIntegrator.step = traced_step
        TRACE["hooks_attached"].append("step")
    except Exception as e:
        log(f"step hook failed: {type(e).__name__}: {e}")
    if len(TRACE["hooks_attached"]) < 3:
        log("WARNING: instrumentation incomplete; the ladder still runs, "
            "but a failure would leave no energy trace")


def main():
    ap = argparse.ArgumentParser(
        description="autohmd's smoke ladder, instrumented")
    ap.add_argument("prepdir", help="directory `autohmd prepare` wrote")
    ap.add_argument("outdir", help="output directory (rep0/ is created)")
    ap.add_argument("--platform", default="cuda", choices=["auto", "cuda", "cpu"])
    a = ap.parse_args()

    tool = load_tool()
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
    except BaseException as e:  # die() raises SystemExit
        TRACE["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
        # run.sh works in a temp dir it deletes on exit, so the trace's tail
        # goes to stdout too -- slurm.out keeps it after the JSON is gone
        log("last minimizations: "
            + json.dumps(TRACE["minimizations"][-3:], default=str))
        log("last steps: "
            + json.dumps(TRACE["steps"][-40:], default=str))
    finally:
        TRACE["wall_s"] = round(time.time() - t0, 1)
        try:
            os.makedirs(a.outdir, exist_ok=True)
            path = os.path.join(a.outdir, "instrumented.json")
            with open(path, "w") as f:
                json.dump(TRACE, f, indent=1, default=str)
            log(f"wrote {path}: {len(TRACE['minimizations'])} minimizations, "
                f"{len(TRACE['steps'])} step chunks, {TRACE['wall_s']}s")
        except Exception as e:
            log(f"could not write instrumented.json: {type(e).__name__}: {e}")
    sys.exit(status)


main()
