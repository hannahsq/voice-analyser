#!/bin/bash
# D-245: R1's round trip (dry run) - both the tract and the pulse estimated. CPU only (16-worker pool); cached tract
# and pulse estimates (D-241's trunk states, D-244's and amendment 1's heads). Skips what exists.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
PY=./.venv/Scripts/python.exe
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d245 $*"; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset D245_SMOKE_N D245_CACHE D245_REP
S=scripts/analysis/d245_round_trip.py
mkdir -p runs/d245
for step in score report; do
  say "d245: $step"
  $PY -u $S $step < /dev/null > runs/d245/$step.log 2>&1 || fail "$step (runs/d245/$step.log)"
done
say "d245: done"
