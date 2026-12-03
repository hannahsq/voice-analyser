#!/usr/bin/env bash
# D-178: D1 render (CPU) with the label check, D5's filter and gate (CPU; private values to runs/d177_private), GPU
# features for D1 and D5 (both seeds), then CPU probes. Every step skips if its output exists.
# Run a copy (runs/chains/), not this file.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d178 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d178_dang.py
mkdir -p runs/d178
say "d178: render D1 (CPU) and label check"
$PY -u $S render > runs/d178/render.log 2>&1 || fail "render or label check (runs/d178/render.log)"
say "d178: D5 calibration and gate (CPU)"
[ -f cache/d178/D5/kl_val.npz ] || $PY -u $S calib runs/d177_private > runs/d178/calib.log 2>&1 || fail "calib or gate (runs/d178/calib.log)"
say "d178: GPU features (D1, D5)"
MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda $PY -u $S features > runs/d178/features.log 2>&1 || fail "features (runs/d178/features.log)"
say "d178: GPU free; probes (CPU)"
$PY -u $S probe runs/d177_private reports/analysis/d178 > runs/d178/probe.log 2>&1 || fail "probe (runs/d178/probe.log)"
say "d178: done"
