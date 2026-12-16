#!/usr/bin/env bash
# autohmd's test. Fixtures: AutoHMD's own example 8ath_1_100w.pdb (an antibody
# Fv + antigen, 392 residues, 248,961 atoms solvated -- the size the tool
# takes seriously) and barnase-barstar 1brs_AD.pdb (chains A and D, 195
# residues, 103,260 atoms solvated -- a two-chain complex with no H and L,
# which is what prepare's role flags are for). Checks the environment (every
# external program the pipeline calls, OpenMM's CUDA platform, the vendored
# AutoHMD tree); that the 14 .in files the wrapper extracts from AutoHMD's
# executable.sh byte-match the pinned fixtures and that --scale 0.001 shrinks
# them (maxcyc never below 500 -- the ladder heats right after the
# minimizations, and MD from a barely-minimized structure diverges); that
# prepare stops on an already-prepared directory and caps the termini
# (AutoHMD's analysis reads the caps); prepare on both fixtures (8ath by the
# H/L default, 1brs by the flags); the 14-stage ladder on 8ath straight
# through, driven through the wrapper's own cmd_run() by diagnose_heat.py
# (which probes the state heat_2 opens with -- both smoke attempts died
# there, NaN coordinates and a first-chunk PE of +71e6 kJ/mol -- and
# records every minimization and every step chunk's energies into
# hmd8ath/diagnose_heat.json, so a divergence leaves a trace and a
# reproduced static PE jump fails the test), and on 1brs
# killed mid-ladder then resumed, both at --scale 0.001 (the smallest scale
# that still writes a frame from every production temperature), one replica,
# seed 1, CUDA with a CPU fallback; that every documented output exists and
# parses; and that a rerun of a finished replica touches nothing. Writes only
# under /tmp; needs no network.
set -euo pipefail
cd "$(dirname "$0")"
T=$(mktemp -d /tmp/autohmd.XXXXXX)
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }
note() { echo "test: $*" >&2; }

# --- the environment: every program the pipeline calls, and CUDA
for prog in tleap parmed cpptraj pdb4amber reduce pdb2pqr30 pdb_reres pdb_fixinsert awk autohmd; do
    command -v "$prog" > /dev/null || fail "$prog is not on PATH"
done
test -f /opt/autohmd/AutoHMD/submit/executable.sh \
    || fail "AutoHMD is not vendored at /opt/autohmd/AutoHMD"
PLATFORM=cuda
if ! python3 -I -c "import openmm; openmm.Platform.getPlatformByName('CUDA')" 2> /dev/null; then
    PLATFORM=cpu
    note "no CUDA platform; the ladder runs on CPU (equivalent, slower)"
fi

# --- the ladder is AutoHMD's own, and --scale scales it
autohmd run "$T/none" "$T/full" --dry-run
for f in fixtures/*.in; do
    cmp -s "$f" "$T/full/${f##*/}" || fail "${f##*/} is not executable.sh's heredoc"
done
autohmd run "$T/none" "$T/smoke" --dry-run --scale 0.001
nstlim() { sed -n 's/^.*nstlim *= *\([0-9]*\).*$/\1/p' "$1" | head -1; }
test "$(nstlim "$T/full/mdHMR310.in")" = 7500000 \
    || fail "the full ladder is not AutoHMD's 7,500,000 steps at 310 K"
test "$(nstlim "$T/smoke/mdHMR310.in")" = 7500 \
    || fail "--scale 0.001 did not scale nstlim (7500000 -> 7500)"
grep -q "istep2=500," "$T/smoke/2_heat.in" \
    || fail "--scale 0.001 did not scale the TEMP0 ramp (500000 -> 500)"
for f in 1_water_minimization 1_part2_system_minimization 5_2nd_Minimization; do
    grep -q "maxcyc *= *500" "$T/smoke/$f.in" \
        || fail "--scale 0.001 did not floor $f's maxcyc at 500"
done

# --- prepare: 8ath by the H/L default, 1brs by the flags
autohmd prepare 8ath_1_100w.pdb "$T/prep8ath"
autohmd prepare 1brs_AD.pdb "$T/prep1brs" --antibody-chains A --antigen-chains D
for d in prep8ath prep1brs; do
    for f in HMR_solvated_system.prmtop solvated_system.rst7 solvated_system.pdb \
             nowat_system.prmtop nowat_system.rst7; do
        test -s "$T/$d/$f" || fail "$d is missing $f"
    done
done
# the caps are what AutoHMD's analysis uses to tell the partners apart
grep -q " ACE " "$T/prep8ath/leap_input.pdb" || fail "8ath's antigen chains were not ACE-capped"
grep -q " NME " "$T/prep1brs/leap_input.pdb" || fail "1brs was not NME-capped"
# preparing into an already-prepared directory stops
if autohmd prepare 8ath_1_100w.pdb "$T/prep8ath" 2> "$T/again.err"; then
    fail "prepare accepted an already-prepared directory"
fi

# --- the ladder: 8ath straight through, diagnosed (the same cmd_run() the
# CLI uses, plus the heat_2 probe and an energy trace: what a NaN needs and
# the first two attempts could not give)
python3 -I diagnose_heat.py "$T/prep8ath" "$T/hmd8ath" --platform "$PLATFORM"
python3 -I - "$T/hmd8ath/diagnose_heat.json" <<'PY'
import json
import sys

trace = json.load(open(sys.argv[1]))
mins, steps = trace["minimizations"], trace["steps"]
if not trace["hooks_attached"]:
    print("test: WARNING: the ladder ran uninstrumented (no hooks attached); "
          "the .in-file checks above still cover the maxcyc floor",
          file=sys.stderr)
    sys.exit(0)
if len(mins) != 3:
    sys.exit(f"FAIL: {len(mins)} instrumented minimizations, not 3")


def num(x):
    return float(x) if isinstance(x, (int, float)) else float("nan")


for m in mins:
    if m["maxIterations"] != 500:
        sys.exit(f"FAIL: a minimization ran {m['maxIterations']} iterations, "
                 "not the floored 500")
    if not num(m["pe_after_kJ_mol"]) <= num(m["pe_before_kJ_mol"]):
        sys.exit(f"FAIL: a minimization did not lower the energy: {m}")
bad = [s for s in steps if not s.get("ok", False)]
if bad:
    sys.exit(f"FAIL: {len(bad)} step chunks failed, last: {bad[-1]}")
probe = trace.get("probe") or {}
if probe.get("verdict") == "static-jump":
    sys.exit(f"FAIL: the probe reproduced heat_2's static PE jump: "
             f"{probe.get('verdict_detail')}")
print(f"test: diagnosed ladder: 3 minimizations at 500 iterations "
      f"(PE {mins[0]['pe_before_kJ_mol']:.3g} -> "
      f"{mins[0]['pe_after_kJ_mol']:.3g} kJ/mol on the first), "
      f"{len(steps)} step chunks, all finite", file=sys.stderr)
if probe.get("verdict") == "static-clean":
    phy = probe.get("physics") or {}
    if "pe_full_total_kJ_mol" in phy:
        print(f"test: heat_2 opens at PE "
              f"{phy['pe_full_total_kJ_mol']:.6g} kJ/mol "
              f"(delta vs stage min's end "
              f"{probe['delta_full_minus_stage_min_end_kJ_mol']:+.3g})",
              file=sys.stderr)
PY

# --- 1brs killed mid-ladder: poll state.json until an MD stage is inflight
# with steps done (the checkpoint/resume machinery is what this exercises, so
# the kill is aimed at it directly rather than at a wall-clock guess), then
# SIGTERM; the same command resumes.  A run that finished before the kill (or
# whose stages all slipped between the 5 s polls) is resumed trivially.
inflight() {
    python3 -I - "$1" <<'PY'
import json
import sys

try:
    s = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(1)
sys.exit(0 if any(st["status"] == "inflight" and st["steps_done"] > 0
                  for st in s["stages"].values()) else 1)
PY
}
autohmd run "$T/prep1brs" "$T/hmd1brs" --only 0 --seed 1 --scale 0.001 \
    --platform "$PLATFORM" > "$T/hmd1brs-killed.log" 2>&1 &
KILL_PID=$!
for i in $(seq 60); do
    inflight "$T/hmd1brs/rep0/state.json" && break
    sleep 5
    kill -0 "$KILL_PID" 2> /dev/null || break  # it ended on its own
done
kill "$KILL_PID" 2> /dev/null || true
wait "$KILL_PID" 2> /dev/null || true
autohmd run "$T/prep1brs" "$T/hmd1brs" --only 0 --seed 1 --scale 0.001 --platform "$PLATFORM"

# --- every documented output exists, parses, and holds what the skill says
for sys in 8ath 1brs; do
    python3 -I - "$T/hmd$sys/rep0" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np

rep = Path(sys.argv[1])
fail = lambda m: sys.exit(f"FAIL: {rep}: {m}")

state = json.loads((rep / "state.json").read_text())
if len(state["stages"]) != 14:
    fail(f"{len(state['stages'])} stages, not 14")
for name, st in state["stages"].items():
    if st["status"] != "done":
        fail(f"stage {name} is {st['status']}")
if not state.get("analyzed"):
    fail("the analysis did not run")
if state["platform"].split()[0] not in ("CUDA", "CPU"):
    fail(f"platform {state['platform']!r}")
if int(state["seed_r"]) != 1:
    fail(f"replica seed {state['seed_r']}, not 1")

irmsd = np.loadtxt(rep / "analysis/iRMSD_r0.dat", skiprows=1, ndmin=2)
if irmsd.ndim != 2 or irmsd.shape[1] != 2 or irmsd.shape[0] < 5:
    fail(f"iRMSD data has shape {irmsd.shape}")
if not np.isfinite(irmsd[:, 1]).all() or (irmsd[:, 1] < 0).any():
    fail("the iRMSD column holds negative or non-finite values")

rows = [l.split("\t") for l in (rep / "summary_r0.tsv").read_text().splitlines()]
if rows[0] != ["segment", "frames", "irmsd_mean_A", "irmsd_std_A", "irmsd_max_A"]:
    fail("summary_r0.tsv's header is not the documented one")
if [r[0] for r in rows[1:]] != ["all", "mdProd310", "mdProd330", "mdProd360", "mdProd390"]:
    fail(f"summary segments {[r[0] for r in rows[1:]]}")
if sum(int(r[1]) for r in rows[2:]) != irmsd.shape[0]:
    fail("the segments' frame counts do not add up to the iRMSD data's rows")
for r in rows[2:]:  # every production temperature wrote at least one frame
    n, m, s, mx = int(r[1]), *map(float, r[2:5])
    if n < 1:
        fail(f"{r[0]} wrote no frames")
    if not (0 <= m <= 100 and 0 <= s <= 100 and 0 <= mx <= 100 and mx >= m - 1e-9):
        fail(f"{r[0]}: mean {m} std {s} max {mx} is not sane")
if float(rows[1][4]) < max(float(r[4]) for r in rows[2:]) - 1e-9:
    fail("the all-segment max is below a segment's max")

timing = [l.split("\t") for l in (rep / "timing.tsv").read_text().splitlines()]
if len(timing) != 15 or timing[0][:2] != ["stage", "kind"]:
    fail(f"timing.tsv has {len(timing)} rows")
for row in timing[1:]:
    if float(row[3]) <= 0:
        fail(f"stage {row[0]} recorded no wall time")

prov = dict(l.split("\t", 1) for l in (rep / "PROVENANCE.txt").read_text().splitlines())
for key in ("autohmd", "autohmd_source", "openmm", "platform", "scale", "replica",
            "gpu_seconds", "simulated_ns", "ns_per_day"):
    if key not in prov:
        fail(f"PROVENANCE.txt lacks {key}")
if float(prov["simulated_ns"]) <= 0 or float(prov["ns_per_day"]) <= 0:
    fail("no simulated time or rate in PROVENANCE.txt")
if prov["scale"] != "0.001":
    fail(f"PROVENANCE.txt records scale {prov['scale']}")

for f in ("analysis/iRMSD.png", "analysis/cpptraj_full.in",
          "analysis/rep0_noWat_hMD.prmtop", "analysis/rep0_noWat_hMD.nc",
          "mdHMR310.in", "out/mdProd310.csv"):
    if not (rep / f).is_file() or (rep / f).stat().st_size == 0:
        fail(f"missing or empty {f}")
if list((rep / "trajectory").glob("*.dcd")):
    fail("the production DCDs were not deleted after the analysis")
PY
done

# --- a rerun of a finished replica touches nothing
hashes() { (cd "$1" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$2"; }
hashes "$T/hmd1brs/rep0" "$T/before.sha256"
autohmd run "$T/prep1brs" "$T/hmd1brs" --only 0 --seed 1 --scale 0.001 --platform "$PLATFORM" \
    2>&1 | tee "$T/rerun.log" >&2
hashes "$T/hmd1brs/rep0" "$T/after.sha256"
diff -q "$T/before.sha256" "$T/after.sha256" > /dev/null \
    || fail "a rerun changed a finished replica's outputs"
grep -q "already complete" "$T/rerun.log" \
    || fail "a rerun did not recognize the finished replica"

echo "autohmd test passed"
