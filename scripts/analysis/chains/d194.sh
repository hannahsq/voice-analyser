#!/usr/bin/env bash
# D-194: the turbulence gain calibrated (CPU; stops if not verified), three arms of interactive-tube renders with their
# uncoupled renders (CPU), the checks (CPU; stops if a check fails or its clips aren't yet heard), teacher v3 features
# (GPU in short bursts), scoring (CPU). Every step skips what exists. Run a copy (runs/chains/), not this file.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d194 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d194_tube_turbulence.py
O=cache/d194
mkdir -p runs/d194 $O
[ "$(git -C ../voice-analyser-synth branch --show-current)" = "main" ] || fail "synth clone not on main"
git -C ../voice-analyser-synth merge-base --is-ancestor e5ad87a HEAD || fail "synth main predates e5ad87a (D-194's option)"
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
say "d194: calibrate the turbulence gain (CPU)"
$PY -u $S calibrate $O > runs/d194/calibrate.log 2>&1 || fail "calibration not verified (runs/d194/calibrate.log)"
say "d194: render three arms with uncoupled renders (CPU)"
$PY -u $S render $O > runs/d194/render.log 2>&1 || fail "render (runs/d194/render.log)"
say "d194: checks (CPU)"
$PY -u $S checks $O > runs/d194/checks.log 2>&1 || fail "checks not passed or clips to hear: stopped before scoring (runs/d194/checks.log)"
say "d194: GPU features (teacher v3)"
MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda $PY -u $S features $O > runs/d194/features.log 2>&1 || fail "features (runs/d194/features.log)"
say "d194: GPU free; score (CPU)"
$PY -u $S score $O > runs/d194/score.log 2>&1 || fail "score (runs/d194/score.log)"
mkdir -p reports/analysis/d194 && cp $O/d194.txt $O/checks.txt $O/calib.json $O/synth_commit.txt reports/analysis/d194/
say "d194: done"
