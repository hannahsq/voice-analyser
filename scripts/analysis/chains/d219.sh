#!/bin/bash
# D-219: render the articulated clips (CPU, power mode balanced), heads and features (GPU, efficiency), report (CPU,
# balanced: the shapes' poles run on a process pool).
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d219 $*"; ./.venv/Scripts/python.exe scripts/power_mode.py efficiency < /dev/null > /dev/null; exit 1; }
export MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda D219_WORKERS=28
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d219_tract_tracking.py
O=cache/d219
mkdir -p runs/d219 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
if [ ! -f $O/rendered ]; then
  $PY scripts/power_mode.py balanced < /dev/null > /dev/null
  say "d219: render (seed 5219, 2000 articulated clips, C and U)"
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -u $S render < /dev/null > runs/d219/render.log 2>&1 || fail "render (runs/d219/render.log)"
  touch $O/rendered
fi
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
for step in heads features; do
  say "d219: $step"
  $PY -u $S $step < /dev/null > runs/d219/$step.log 2>&1 || fail "$step (runs/d219/$step.log)"
done
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
say "d219: report"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -u $S report < /dev/null > runs/d219/report.log 2>&1 || fail "report (runs/d219/report.log)"
mkdir -p reports/analysis/d219 && cp $O/synth_commit.txt reports/analysis/d219/
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d219: done"
