#!/usr/bin/env bash
# D-186: kl, tube and chimera renders (CPU), teacher v3 features (GPU in short bursts), scoring (CPU).
# Every step skips what exists. Run a copy (runs/chains/), not this file.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d186 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d186_realness.py
O=cache/d186
export CHIMERA_DRIVER='C:\github\voice-analyser\scratchpad\chimera_driver\target\release\chimera-driver.exe'
mkdir -p runs/d186
say "d186: render kl, tube, chimera (CPU)"
$PY -u $S render $O > runs/d186/render.log 2>&1 || fail "render (runs/d186/render.log)"
say "d186: GPU features (teacher v3)"
MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda $PY -u $S features $O > runs/d186/features.log 2>&1 || fail "features (runs/d186/features.log)"
say "d186: GPU free; score (CPU)"
$PY -u $S score $O > runs/d186/score.log 2>&1 || fail "score (runs/d186/score.log)"
mkdir -p reports/analysis/d186 && cp $O/d186.txt reports/analysis/d186/
say "d186: done"
