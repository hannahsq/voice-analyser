#!/bin/bash
# D-243 amendment 1 (reported only): a WSD-style decay stage from each D-243 head's best weights, ten heads in
# parallel (CPU, two threads each), then D-243's own score and report on the decayed heads. Waits for D-243's chain
# to finish first. Every step skips what exists.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
PY=./.venv/Scripts/python.exe
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { $PY scripts/power_mode.py efficiency < /dev/null > /dev/null 2>&1; say "FAILED: d243_decay $*"; exit 1; }
until grep -q "d243: done\|FAILED: d243 " "$LOG"; do sleep 60; done
grep -q "FAILED: d243 " "$LOG" && { say "d243_decay: not started (D-243's chain failed)"; exit 1; }
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 D243_THREADS=2
export D243_CACHE=cache/d243/decay D243_REP=reports/analysis/d243/decay
unset D243_SMOKE_N D243_EPOCHS
S=scripts/analysis/d243_a3_pulse_head.py
D=scripts/analysis/d243_decay.py
mkdir -p runs/d243_decay
$PY scripts/power_mode.py balanced < /dev/null >> runs/d243_decay/power.log 2>&1; say "d243_decay: power mode -> balanced ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
$PY -u $D prep < /dev/null > runs/d243_decay/prep.log 2>&1 || fail "prep (runs/d243_decay/prep.log)"
say "d243_decay: heads (10 in parallel)"
pids=()
for tk in bi1 bi2; do
  for a in L S LS1 LS3 LS1b; do
    $PY -u $D decay $tk $a < /dev/null > runs/d243_decay/heads_${tk}_${a}.log 2>&1 &
    pids+=($!)
  done
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
[ $rc -eq 0 ] || fail "heads (runs/d243_decay/heads_*.log)"
for step in score report; do
  say "d243_decay: $step"
  $PY -u $S $step < /dev/null > runs/d243_decay/$step.log 2>&1 || fail "$step (runs/d243_decay/$step.log)"
done
$PY -u $D relabel < /dev/null >> runs/d243_decay/report.log 2>&1 || fail "relabel"
$PY scripts/power_mode.py efficiency < /dev/null >> runs/d243_decay/power.log 2>&1; say "d243_decay: power mode -> efficiency ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
say "d243_decay: done"
