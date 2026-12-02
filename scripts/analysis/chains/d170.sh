#!/usr/bin/env bash
# D-170: v3.1's frozen trunk on murmur frames. CPU render and labels, GPU features (both seeds), CPU probes.
# Every step skips if its output exists. Run a copy (runs/chains/), not this file.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d170 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d170_murmur_probe.py
mkdir -p runs/d170
say "d170: started (CPU render, GPU features, CPU probes)"
$PY -u $S render > runs/d170/render.log 2>&1 || fail "render (runs/d170/render.log)"
$PY -u $S cvlabels > runs/d170/cvlabels.log 2>&1 || fail "cvlabels"
say "d170: GPU features"
MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda $PY -u $S features > runs/d170/features.log 2>&1 || fail "features (runs/d170/features.log)"
say "d170: GPU free; probes (CPU)"
$PY -u $S probe reports/analysis/d170 > runs/d170/probe.log 2>&1 || fail "probe (runs/d170/probe.log)"
say "d170: done"
