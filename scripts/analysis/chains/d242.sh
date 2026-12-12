#!/bin/bash
# D-242: D-241 with teacher v3's channel augmentation on the trunk's input. Trunk pass (GPU), score and report (CPU).
# Every step skips what exists. Reads D-223/D-224/D-236's caches and clips and D-222's head weights.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { $PY scripts/power_mode.py efficiency < /dev/null > /dev/null 2>&1; say "FAILED: d242 $*"; exit 1; }
export VA_DEVICE=cuda MIOPEN_FIND_MODE=FAST OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset D242_SMOKE_N D242_CACHE D242_REP
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d242_augmented_tract.py
for f in cache/d224/feat_eval.npz cache/d222/head_bi1_LF.pt cache/d222/head_bi2_LF.pt; do
  [ -f "$f" ] || fail "missing $f"
done
mkdir -p runs/d242
$PY scripts/power_mode.py efficiency < /dev/null >> runs/d242/power.log 2>&1
say "d242: trunk (GPU)"
$PY -u $S trunk < /dev/null > runs/d242/trunk.log 2>&1 || fail "trunk (runs/d242/trunk.log)"
$PY scripts/power_mode.py balanced < /dev/null >> runs/d242/power.log 2>&1; say "d242: power mode -> balanced ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
for step in score report; do
  say "d242: $step"
  $PY -u $S $step < /dev/null > runs/d242/$step.log 2>&1 || fail "$step (runs/d242/$step.log)"
done
$PY scripts/power_mode.py efficiency < /dev/null >> runs/d242/power.log 2>&1; say "d242: power mode -> efficiency ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
say "d242: done"
