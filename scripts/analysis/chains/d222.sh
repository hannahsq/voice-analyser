#!/bin/bash
# D-222: render the cascade clips (CPU, balanced), heads, features and reachability fits (GPU, efficiency), report (CPU,
# balanced). Every step skips what exists.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d222 $*"; ./.venv/Scripts/python.exe scripts/power_mode.py efficiency < /dev/null > /dev/null; exit 1; }
export MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda D222_WORKERS=28
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d222_cascade_derived.py
O=cache/d222
mkdir -p runs/d222 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
say "d222: render"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -u $S render < /dev/null > runs/d222/render.log 2>&1 || fail "render (runs/d222/render.log)"
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
for step in heads features reach; do
  say "d222: $step"
  $PY -u $S $step < /dev/null > runs/d222/$step.log 2>&1 || fail "$step (runs/d222/$step.log)"
done
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
say "d222: report"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -u $S report < /dev/null > runs/d222/report.log 2>&1 || fail "report (runs/d222/report.log)"
mkdir -p reports/analysis/d222 && cp $O/synth_commit.txt reports/analysis/d222/
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d222: done"
