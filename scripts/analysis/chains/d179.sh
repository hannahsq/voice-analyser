#!/usr/bin/env bash
# D-179: S1 and DS1 renders (CPU) with the label check, S5 and DS5 filters and gates (CPU; private values to runs/d177_private), GPU
# features for S1, S5, DS1, DS5 (both seeds), then CPU probes. Every step skips if its output exists.
# Run a copy (runs/chains/), not this file.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d179 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d179_source.py
mkdir -p runs/d179
say "d179: render S1, DS1 (CPU) and label check"
$PY -u $S render > runs/d179/render.log 2>&1 || fail "render or label check (runs/d179/render.log)"
say "d179: S5, DS5 calibration and gates (CPU)"
[ -f cache/d179/DS5/kl_val.npz ] || $PY -u $S calib runs/d177_private > runs/d179/calib.log 2>&1 || fail "calib or gate (runs/d179/calib.log)"
say "d179: GPU features (S1, S5, DS1, DS5)"
MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda $PY -u $S features > runs/d179/features.log 2>&1 || fail "features (runs/d179/features.log)"
say "d179: GPU free; probes (CPU)"
$PY -u $S probe runs/d177_private reports/analysis/d179 > runs/d179/probe.log 2>&1 || fail "probe (runs/d179/probe.log)"
say "d179: done"
