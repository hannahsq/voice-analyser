#!/bin/bash
# D-241: D-240's tract re-render on stationary and moving-f0 versions of the same draws (CPU only). Every step
# skips what exists. Reads D-223/D-224/D-236's caches and clips and D-222's head weights.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d241 $*"; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset D241_SMOKE_N D241_CACHE D241_REP
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d241_moving_tract.py
for f in cache/d224/feat_eval.npz cache/d236/trunk_vibrato.npz cache/d236/trunk_drift.npz cache/d236/trunk_fast.npz cache/d222/head_bi1_LF.pt cache/d222/head_bi2_LF.pt; do
  [ -f "$f" ] || fail "missing $f"
done
mkdir -p runs/d241
$PY scripts/power_mode.py balanced < /dev/null >> runs/d241/power.log 2>&1; say "d241: power mode -> balanced ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
for step in score report; do
  say "d241: $step"
  $PY -u $S $step < /dev/null > runs/d241/$step.log 2>&1 || { $PY scripts/power_mode.py efficiency < /dev/null > /dev/null 2>&1; fail "$step (runs/d241/$step.log)"; }
done
$PY scripts/power_mode.py efficiency < /dev/null >> runs/d241/power.log 2>&1; say "d241: power mode -> efficiency ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
say "d241: done"
