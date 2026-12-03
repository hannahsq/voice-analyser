#!/usr/bin/env bash
# D-176: current KL against a band-shape control on murmur frames. CPU calibration, filter and gate; GPU features
# (both seeds, KL clips only); CPU probes. Every step skips if its output exists. Run a copy (runs/chains/), not this file.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d176 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d176_bright.py
mkdir -p runs/d176
say "d176: started (CPU calibration, filter, gate)"
$PY -u $S calib fit > runs/d176/calib.log 2>&1 || fail "calib (runs/d176/calib.log)"
$PY -u $S filter > runs/d176/filter.log 2>&1 || fail "filter (runs/d176/filter.log)"
[ -f cache/d176/gate.json ] && grep -q '"passed": true' cache/d176/gate.json || \
  $PY -u $S gate > runs/d176/gate.log 2>&1 || fail "gate not passed (runs/d176/gate.log)"
say "d176: GPU features"
MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda $PY -u $S features > runs/d176/features.log 2>&1 || fail "features (runs/d176/features.log)"
say "d176: GPU free; probes (CPU)"
$PY -u $S probe reports/analysis/d176 > runs/d176/probe.log 2>&1 || fail "probe (runs/d176/probe.log)"
say "d176: done"
