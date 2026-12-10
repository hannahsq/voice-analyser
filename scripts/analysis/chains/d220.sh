#!/bin/bash
# D-220: recover the clips' tract parameters and draw E1's data (CPU, power mode balanced), train E1 and the heads (GPU,
# efficiency), report (CPU, balanced: the shapes' poles run on a process pool). Every step skips what exists.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d220 $*"; ./.venv/Scripts/python.exe scripts/power_mode.py efficiency < /dev/null > /dev/null; exit 1; }
export MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda D220_WORKERS=28
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d220_tract_emulator.py
O=cache/d220
mkdir -p runs/d220 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
for step in labels emudata; do
  say "d220: $step"
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -u $S $step < /dev/null > runs/d220/$step.log 2>&1 || fail "$step (runs/d220/$step.log)"
done
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
for step in emutrain heads; do
  say "d220: $step"
  $PY -u $S $step < /dev/null > runs/d220/$step.log 2>&1 || fail "$step (runs/d220/$step.log)"
done
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
say "d220: report"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -u $S report < /dev/null > runs/d220/report.log 2>&1 || fail "report (runs/d220/report.log)"
mkdir -p reports/analysis/d220 && cp $O/synth_commit.txt reports/analysis/d220/
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d220: done"
