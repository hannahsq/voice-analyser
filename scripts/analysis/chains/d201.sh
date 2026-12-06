#!/usr/bin/env bash
# D-201: renders (CPU), features (GPU in short bursts), scoring and the rule (GPU bursts, then CPU). Every step skips
# what exists. Run a copy (runs/chains/), not this file.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d201 $*"; exit 1; }
export MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d201_noise_sensitivity.py
O=cache/d201
mkdir -p runs/d201 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
for step in render features score; do
  say "d201: $step"
  $PY -u $S $step $O > runs/d201/$step.log 2>&1 || fail "$step (runs/d201/$step.log)"
done
mkdir -p reports/analysis/d201 && cp $O/d201.txt $O/d201.json $O/synth_commit.txt reports/analysis/d201/
say "d201: done"
