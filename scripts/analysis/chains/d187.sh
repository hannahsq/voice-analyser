#!/usr/bin/env bash
# D-187's record: KL renders with the LF area fix (CPU), teacher v3 features (GPU in short bursts), scoring beside
# D-186's KL cache (CPU). Every step skips what exists. Run a copy (runs/chains/), not this file.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d187 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d187_realness.py
O=cache/d187
mkdir -p runs/d187
say "d187: render kl (CPU)"
$PY -u $S render $O > runs/d187/render.log 2>&1 || fail "render (runs/d187/render.log)"
say "d187: GPU features (teacher v3)"
MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda $PY -u $S features $O > runs/d187/features.log 2>&1 || fail "features (runs/d187/features.log)"
say "d187: GPU free; score (CPU)"
$PY -u $S score $O cache/d186 > runs/d187/score.log 2>&1 || fail "score (runs/d187/score.log)"
mkdir -p reports/analysis/d187 && cp $O/d187.txt reports/analysis/d187/
say "d187: done"
