#!/bin/bash
# D-243: A3's dry run. Truth cycles and HB tensors (CPU pool), ten heads in parallel (CPU, two threads each), scoring
# (CPU pool) and report. Every step skips what exists. Reads D-223/D-224/D-234/D-235/D-236's caches.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
PY=./.venv/Scripts/python.exe
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { $PY scripts/power_mode.py efficiency < /dev/null > /dev/null 2>&1; say "FAILED: d243 $*"; exit 1; }
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 D243_THREADS=2
unset D243_SMOKE_N D243_CACHE D243_REP D243_EPOCHS
S=scripts/analysis/d243_a3_pulse_head.py
for f in cache/d235/feat_train.npz cache/d235/feat_eval.npz cache/d236/feat_vibrato.npz cache/d236/trunk_fast.npz cache/d224/feat_eval.npz; do
  [ -f "$f" ] || fail "missing $f"
done
mkdir -p runs/d243
$PY scripts/power_mode.py balanced < /dev/null >> runs/d243/power.log 2>&1; say "d243: power mode -> balanced ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
say "d243: truth"
$PY -u $S truth < /dev/null > runs/d243/truth.log 2>&1 || fail "truth (runs/d243/truth.log)"
say "d243: heads (10 in parallel)"
pids=()
for tk in bi1 bi2; do
  for a in L S LS1 LS3 LS1b; do
    $PY -u $S heads $tk $a < /dev/null > runs/d243/heads_${tk}_${a}.log 2>&1 &
    pids+=($!)
  done
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
[ $rc -eq 0 ] || fail "heads (runs/d243/heads_*.log)"
for step in score report; do
  say "d243: $step"
  $PY -u $S $step < /dev/null > runs/d243/$step.log 2>&1 || fail "$step (runs/d243/$step.log)"
done
$PY scripts/power_mode.py efficiency < /dev/null >> runs/d243/power.log 2>&1; say "d243: power mode -> efficiency ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
say "d243: done"
