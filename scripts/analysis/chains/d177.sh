#!/usr/bin/env bash
# D-177: GPU features for A5 and A6 (KL clips only, both seeds), then CPU probes. The private steps (prep, MFA, target,
# calib, check, partb) run by hand beforehand, with private paths. Every step skips if its output exists.
# Run a copy (runs/chains/), not this file.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d177 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d177_level.py
mkdir -p runs/d177
say "d177: GPU features (A5, A6)"
MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda $PY -u $S features > runs/d177/features.log 2>&1 || fail "features (runs/d177/features.log)"
say "d177: GPU free; probes (CPU)"
$PY -u $S probe runs/d177_private reports/analysis/d177 > runs/d177/probe.log 2>&1 || fail "probe (runs/d177/probe.log)"
say "d177: done"
