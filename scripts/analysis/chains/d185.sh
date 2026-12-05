#!/usr/bin/env bash
# D-185: M1 render (CPU) with the label and area checks, GPU features for M1 (both seeds), then CPU probes.
# Every step skips if its output exists. Run a copy (runs/chains/), not this file.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d185 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d185_mech.py
mkdir -p runs/d185
say "d185: render M1 (CPU), label and area checks"
$PY -u $S render > runs/d185/render.log 2>&1 || fail "render or checks (runs/d185/render.log)"
say "d185: GPU features (M1)"
MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda $PY -u $S features > runs/d185/features.log 2>&1 || fail "features (runs/d185/features.log)"
say "d185: GPU free; probes (CPU)"
$PY -u $S probe reports/analysis/d185 > runs/d185/probe.log 2>&1 || fail "probe (runs/d185/probe.log)"
say "d185: done"
