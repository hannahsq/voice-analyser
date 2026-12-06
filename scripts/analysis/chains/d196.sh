#!/usr/bin/env bash
# D-196 stage 1: Parakeet and teacher v3 features (GPU in short bursts) for D-045's train_v2 crops, every scored set,
# and the real corpora (Zeroth test, speechocean762 adults, VocalSet); then scoring (added once the features exist).
# Every step skips what exists. Run a copy (runs/chains/), not this file.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d196 $*"; exit 1; }
export MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d196_parakeet_realness.py
O=cache/d196
mkdir -p runs/d196 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
for step in negatives sets real; do
  say "d196: $step (GPU)"
  $PY -u $S $step $O > runs/d196/$step.log 2>&1 || fail "$step (runs/d196/$step.log)"
done
say "d196: features done"
say "d196: stage 1 scoring (GPU in short bursts, then CPU)"
$PY -u $S score $O > runs/d196/score.log 2>&1 || fail "score (runs/d196/score.log)"
mkdir -p reports/analysis/d196 && cp $O/stage1.txt $O/stage1.json $O/synth_commit.txt reports/analysis/d196/
say "d196: stage 1 layers and combinations (GPU in short bursts; reported)"
$PY -u $S layers $O > runs/d196/layers.log 2>&1 || fail "layers (runs/d196/layers.log)"
cp $O/layers.txt $O/layers.json reports/analysis/d196/
say "d196: stage 1 done"
