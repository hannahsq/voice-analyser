#!/usr/bin/env bash
# D-205: the synthetic vowels (CPU), the stores' tracker on them (GPU, short bursts), every arm's recovered source and
# its measures (CPU), the real voices (CPU, reported), the report. Every step skips what exists. Run a copy (runs/chains/).
set -u
cd /c/github/voice-analyser
export VA_DEVICE=cuda MIOPEN_FIND_MODE=FAST
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d205 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d205_inverse_filters.py
O=cache/d205
mkdir -p runs/d205 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
for step in clips track invert real report; do
  if [ "$step" = invert ] && [ -f $O/rows.csv ]; then continue; fi
  if [ "$step" = real ] && [ -f $O/real.csv ]; then continue; fi
  say "d205: $step"
  $PY -X utf8 -u $S $step $O > runs/d205/$step.log 2>&1 || fail "$step (runs/d205/$step.log)"
done
mkdir -p reports/analysis/d205 && cp $O/d205.txt $O/d205.json $O/rows.csv $O/real.csv $O/synth_commit.txt reports/analysis/d205/
say "d205: done"
