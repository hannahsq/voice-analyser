#!/usr/bin/env bash
# D-188: CHIMERA's area functions (CPU), six arms of KL renders (CPU), the registered checks (CPU; the chain stops
# here if any fails; amendment 1 adds the turbulence calibration before the renders), teacher v3 features (GPU in short bursts), scoring (CPU). Every step skips what exists.
# Run a copy (runs/chains/), not this file. Needs voice-analyser-synth on the chimera-source branch.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d188 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d188_parts.py
O=cache/d188
export CHIMERA_DRIVER='C:\github\voice-analyser\scratchpad\chimera_driver\target\release\chimera-driver.exe'
mkdir -p runs/d188 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
[ "$(git -C ../voice-analyser-synth branch --show-current)" = "chimera-source" ] || fail "synth clone not on chimera-source"
say "d188: CHIMERA tracks (CPU)"
$PY -u $S tracks $O > runs/d188/tracks.log 2>&1 || fail "tracks (runs/d188/tracks.log)"
say "d188: turbulence calibration (CPU; amendment 1)"
$PY -u $S calibrate $O > runs/d188/calibrate.log 2>&1 || fail "calibrate (runs/d188/calibrate.log)"
say "d188: render six arms (CPU)"
$PY -u $S render $O > runs/d188/render.log 2>&1 || fail "render (runs/d188/render.log)"
say "d188: registered checks (CPU)"
$PY -u $S checks $O > runs/d188/checks.log 2>&1 || fail "checks not passed: stopped before scoring (runs/d188/checks.log)"
say "d188: GPU features (teacher v3)"
MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda $PY -u $S features $O > runs/d188/features.log 2>&1 || fail "features (runs/d188/features.log)"
say "d188: GPU free; score (CPU)"
$PY -u $S score $O > runs/d188/score.log 2>&1 || fail "score (runs/d188/score.log)"
mkdir -p reports/analysis/d188 && cp $O/d188.txt $O/checks.txt $O/synth_commit.txt reports/analysis/d188/
say "d188: done"
