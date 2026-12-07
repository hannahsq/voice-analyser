#!/usr/bin/env bash
# D-202: CHIMERA's comb grid and the renders (CPU), features (GPU in short bursts), scoring and the rules (GPU bursts,
# then CPU). Every step skips what exists. Run a copy (runs/chains/), not this file.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d202 $*"; exit 1; }
export MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d202_resynth_source.py
O=cache/d202
mkdir -p runs/d202 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
for step in grid render features score; do
  say "d202: $step"
  $PY -u $S $step $O > runs/d202/$step.log 2>&1 || fail "$step (runs/d202/$step.log)"
done
mkdir -p reports/analysis/d202 && cp $O/d202.txt $O/d202.json $O/fits.csv $O/synth_commit.txt reports/analysis/d202/
say "d202: done"
