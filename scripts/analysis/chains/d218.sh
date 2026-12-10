#!/bin/bash
# D-218: render the training clips (CPU, power mode balanced), features and heads (GPU, efficiency), report.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d218 $*"; ./.venv/Scripts/python.exe scripts/power_mode.py efficiency < /dev/null > /dev/null; exit 1; }
export MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda
PY=./.venv/Scripts/python.exe
O=cache/d218
mkdir -p runs/d218 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
if [ ! -f $O/train/rendered ]; then
  $PY scripts/power_mode.py balanced < /dev/null > /dev/null
  say "d218: render (seed 5218, 5000 speaker draws x 2 targets, C and U)"
  D203_SEED=5218 D203_N=5000 D203_NK=0 D203_WORKERS=28 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    $PY -u scripts/analysis/d203_tract_probe.py render $O/train < /dev/null > runs/d218/render.log 2>&1 || fail "render (runs/d218/render.log)"
  touch $O/train/rendered
fi
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
for step in features heads report; do
  say "d218: $step"
  $PY -u scripts/analysis/d218_tract_head.py $step < /dev/null > runs/d218/$step.log 2>&1 || fail "$step (runs/d218/$step.log)"
done
cp $O/synth_commit.txt reports/analysis/d218/
say "d218: done"
