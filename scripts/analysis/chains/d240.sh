#!/bin/bash
# D-240: the trunk's tract estimate re-rendered with each clip's exact glottal area (CPU only). Every step skips what
# exists. Reads D-223's cached features and clips and D-222's head weights.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d240 $*"; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset D240_SMOKE_N D240_CACHE D240_REP
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d240_tract_rerender.py
for f in cache/d223/feat_eval_bi1.npz cache/d223/feat_eval_bi2.npz cache/d222/head_bi1_LF.pt cache/d222/head_bi2_LF.pt; do
  [ -f "$f" ] || fail "missing $f"
done
mkdir -p runs/d240
$PY scripts/power_mode.py balanced < /dev/null >> runs/d240/power.log 2>&1; say "d240: power mode -> balanced ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
for step in score report; do
  say "d240: $step"
  $PY -u $S $step < /dev/null > runs/d240/$step.log 2>&1 || { $PY scripts/power_mode.py efficiency < /dev/null > /dev/null 2>&1; fail "$step (runs/d240/$step.log)"; }
done
$PY scripts/power_mode.py efficiency < /dev/null >> runs/d240/power.log 2>&1; say "d240: power mode -> efficiency ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
say "d240: done"
