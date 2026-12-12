#!/bin/bash
# D-244 amendment 2 (reported only): W1L, D-244's W1 at 80 epochs, LS1, two seeds, both trunks, on the
# GPU three at a time; own cache and scoring; report against D-244's arms. Waits for amendment 1's chain. Skips what exists.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
PY=./.venv/Scripts/python.exe
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { $PY scripts/power_mode.py efficiency < /dev/null > /dev/null 2>&1; say "FAILED: d244_w1l $*"; exit 1; }
until grep -q "d244_long: done\|FAILED: d244_long " "$LOG"; do sleep 60; done
grep -q "FAILED: d244_long " "$LOG" && { say "d244_w1l: not started (amendment 1's chain failed)"; exit 1; }
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 D243_THREADS=2 VA_DEVICE=cuda MIOPEN_FIND_MODE=FAST
export D243_CACHE=cache/d244/long_w1l D244_REP=reports/analysis/d244/long_w1l
unset D243_SMOKE_N D244_EPOCHS D244_C_MAX D244_DEVICE
S=scripts/analysis/d244_long_w1l.py
mkdir -p runs/d244_w1l
$PY scripts/power_mode.py balanced < /dev/null >> runs/d244_w1l/power.log 2>&1; say "d244_w1l: power mode -> balanced ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
$PY -u $S prep < /dev/null > runs/d244_w1l/prep.log 2>&1 || fail "prep"
say "d244_w1l: heads (4, three at a time on the GPU)"
rc=0; pids=()
for tk in bi1 bi2; do for s in 243 244; do
  [ -f cache/d244/long_w1l/head_${tk}_W1L_LS1_s${s}.npz ] && continue
  $PY -u $S heads $tk $s < /dev/null > runs/d244_w1l/heads_${tk}_W1L_s${s}.log 2>&1 &
  pids+=($!)
  if [ ${#pids[@]} -ge 3 ]; then wait ${pids[0]} || rc=1; pids=("${pids[@]:1}"); fi
done; done
for p in "${pids[@]}"; do wait $p || rc=1; done
[ $rc -eq 0 ] || fail "heads (runs/d244_w1l/heads_*.log)"
for step in score report; do
  say "d244_w1l: $step"
  $PY -u $S $step < /dev/null > runs/d244_w1l/$step.log 2>&1 || fail "$step (runs/d244_w1l/$step.log)"
done
$PY scripts/power_mode.py efficiency < /dev/null >> runs/d244_w1l/power.log 2>&1; say "d244_w1l: power mode -> efficiency ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
say "d244_w1l: done"
