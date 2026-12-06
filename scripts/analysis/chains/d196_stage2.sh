#!/usr/bin/env bash
# D-196 stage 2: CHIMERA tracks (CPU), the factorial's renders (CPU), features (GPU in short bursts), the discriminators
# and flags (GPU bursts, then CPU). Every step skips what exists. Run a copy (runs/chains/), not this file.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d196 stage 2 $*"; exit 1; }
export MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda
export CHIMERA_DRIVER='C:\github\voice-analyser\scratchpad\chimera_driver\target\release\chimera-driver.exe'
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d196_factorial.py
O=cache/d196/stage2
mkdir -p runs/d196 $O
[ "$(git -C ../voice-analyser-synth branch --show-current)" = "main" ] || fail "synth clone not on main"
git -C ../voice-analyser-synth merge-base --is-ancestor 5bf8112 HEAD || fail "synth main predates 5bf8112"
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
for step in tracks render features score; do
  say "d196 stage 2: $step"
  $PY -u $S $step $O > runs/d196/stage2_$step.log 2>&1 || fail "$step (runs/d196/stage2_$step.log)"
done
mkdir -p reports/analysis/d196 && cp $O/stage2.txt $O/stage2.json reports/analysis/d196/ && cp $O/synth_commit.txt reports/analysis/d196/stage2_synth_commit.txt
say "d196 stage 2: done"
