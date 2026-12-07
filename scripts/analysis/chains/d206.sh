#!/usr/bin/env bash
# D-206: teacher v3.1's length head on D-204's recordings (GPU, short windows), the per-recording cell spectra (real,
# D-204's null and the moving-zero recovery renders; CPU), the report. Every step skips what exists. Run a copy
# (runs/chains/). Needs D-204's alignments in cache/d204/align.
set -u
cd /c/github/voice-analyser
export VA_DEVICE=cuda MIOPEN_FIND_MODE=FAST
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d206 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d206_piriform_dynamic.py
O=cache/d206
mkdir -p runs/d206 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
for step in vtl measure report; do
  say "d206: $step"
  $PY -X utf8 -u $S $step $O > runs/d206/$step.log 2>&1 || fail "$step (runs/d206/$step.log)"
  [ "$step" = vtl ] && say "d206: GPU free"
done
mkdir -p reports/analysis/d206 && cp $O/d206.txt $O/d206.json $O/cells.csv $O/synth_commit.txt reports/analysis/d206/
say "d206: done"
