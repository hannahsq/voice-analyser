#!/bin/bash
# D-223 (A2): render and labels (CPU, balanced), features and probes (GPU, efficiency), re-render scoring and report
# (CPU, balanced). Every step skips what exists.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d223 $*"; ./.venv/Scripts/python.exe scripts/power_mode.py efficiency < /dev/null > /dev/null; exit 1; }
export MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda D223_WORKERS=28
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d223_area_pulse_probe.py
O=cache/d223
mkdir -p runs/d223 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
say "d223: render"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -u $S render < /dev/null > runs/d223/render.log 2>&1 || fail "render (runs/d223/render.log)"
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
for step in features heads; do
  say "d223: $step"
  $PY -u $S $step < /dev/null > runs/d223/$step.log 2>&1 || fail "$step (runs/d223/$step.log)"
done
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
for step in score report; do
  say "d223: $step"
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -u $S $step < /dev/null > runs/d223/$step.log 2>&1 || fail "$step (runs/d223/$step.log)"
done
mkdir -p reports/analysis/d223 && cp $O/synth_commit.txt reports/analysis/d223/
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d223: done"
