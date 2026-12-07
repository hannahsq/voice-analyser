#!/usr/bin/env bash
# D-203: steady tube renders (CPU), teacher v3.1 and Parakeet features (GPU in short bursts), probes and the rule (CPU).
# Every step skips what exists. Run a copy (runs/chains/), not this file.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d203 $*"; exit 1; }
export MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d203_tract_probe.py
O=cache/d203
mkdir -p runs/d203 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
for step in render features probe; do
  say "d203: $step"
  $PY -u $S $step $O > runs/d203/$step.log 2>&1 || fail "$step (runs/d203/$step.log)"
done
mkdir -p reports/analysis/d203 && cp $O/d203.txt $O/d203.json $O/synth_commit.txt reports/analysis/d203/
say "d203: done"
