#!/usr/bin/env bash
# D-197: the turbulence gain calibrated (CPU; stops if not verified), two arms of train_v2 renders (CPU), the checks
# (CPU; stops if a check fails or its clips aren't yet heard), teacher v3 features
# (GPU in short bursts), scoring (CPU). Every step skips what exists. Run a copy (runs/chains/), not this file.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d197 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d197_turbulence_aspiration.py
O=cache/d197
mkdir -p runs/d197 $O
[ "$(git -C ../voice-analyser-synth branch --show-current)" = "main" ] || fail "synth clone not on main"
git -C ../voice-analyser-synth merge-base --is-ancestor 9df568f HEAD || fail "synth main predates 9df568f (D-197's option)"
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
say "d197: calibrate the turbulence gain (CPU)"
$PY -u $S calibrate $O > runs/d197/calibrate.log 2>&1 || fail "calibration not verified (runs/d197/calibrate.log)"
say "d197: render two arms (CPU)"
$PY -u $S render $O > runs/d197/render.log 2>&1 || fail "render (runs/d197/render.log)"
say "d197: checks (CPU)"
$PY -u $S checks $O > runs/d197/checks.log 2>&1 || fail "checks not passed or clips to hear: stopped before scoring (runs/d197/checks.log)"
say "d197: GPU features (teacher v3)"
MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda $PY -u $S features $O > runs/d197/features.log 2>&1 || fail "features (runs/d197/features.log)"
say "d197: GPU free; score (CPU)"
$PY -u $S score $O > runs/d197/score.log 2>&1 || fail "score (runs/d197/score.log)"
mkdir -p reports/analysis/d197 && cp $O/d197.txt $O/checks.txt $O/calib.json $O/synth_commit.txt reports/analysis/d197/
say "d197: done"
