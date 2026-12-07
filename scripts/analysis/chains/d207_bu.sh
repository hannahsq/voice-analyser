#!/usr/bin/env bash
# D-207 amendment 2 (reported): the body-cover area through the uncoupled tube. Needs D-207's chain done (cache/d207).
# Re-render (CPU), the stores' tracker (GPU, short bursts), fits (CPU), the report. Run a copy (runs/chains/).
set -u
cd /c/github/voice-analyser
export VA_DEVICE=cuda MIOPEN_FIND_MODE=FAST
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d207_bu $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d207_bc_uncoupled.py
O=cache/d207_bu
[ -f cache/d207/d207.json ] || fail "D-207 not done"
mkdir -p runs/d207_bu $O
for step in clips track fit report; do
  say "d207_bu: $step"
  if [ "$step" = clips ] || [ "$step" = report ]; then
    $PY -X utf8 -u $S $step $O cache/d207 > runs/d207_bu/$step.log 2>&1 || fail "$step (runs/d207_bu/$step.log)"
  else
    $PY -X utf8 -u $S $step $O > runs/d207_bu/$step.log 2>&1 || fail "$step (runs/d207_bu/$step.log)"
  fi
  if [ "$step" = track ]; then say "d207_bu: GPU free"; fi
done
mkdir -p reports/analysis/d207 && cp $O/d207_bu.txt $O/d207_bu.json reports/analysis/d207/
say "d207_bu: done"
