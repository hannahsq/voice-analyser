#!/bin/bash
# D-244 amendment 1 (reported only): W3L and W10L, D-244's W3 and W10 at 80 epochs, LS1, two seeds, both trunks, on the
# GPU three at a time; own cache and scoring; report against D-244's arms. Waits for D-244's chain. Skips what exists.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
PY=./.venv/Scripts/python.exe
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { $PY scripts/power_mode.py efficiency < /dev/null > /dev/null 2>&1; say "FAILED: d244_long $*"; exit 1; }
until grep -q "d244: done\|FAILED: d244 " "$LOG"; do sleep 60; done
grep -q "FAILED: d244 " "$LOG" && { say "d244_long: not started (D-244's chain failed)"; exit 1; }
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 D243_THREADS=2 VA_DEVICE=cuda MIOPEN_FIND_MODE=FAST
export D243_CACHE=cache/d244/long D244_REP=reports/analysis/d244/long
unset D243_SMOKE_N D244_EPOCHS D244_C_MAX D244_DEVICE
S=scripts/analysis/d244_long.py
mkdir -p runs/d244_long
$PY scripts/power_mode.py balanced < /dev/null >> runs/d244_long/power.log 2>&1; say "d244_long: power mode -> balanced ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
$PY -u $S prep < /dev/null > runs/d244_long/prep.log 2>&1 || fail "prep"
say "d244_long: heads (8, three at a time on the GPU)"
rc=0; pids=()
for a in W3L W10L; do for tk in bi1 bi2; do for s in 243 244; do
  [ -f cache/d244/long/head_${tk}_${a}_LS1_s${s}.npz ] && continue
  $PY -u $S heads $a $tk $s < /dev/null > runs/d244_long/heads_${tk}_${a}_s${s}.log 2>&1 &
  pids+=($!)
  if [ ${#pids[@]} -ge 3 ]; then wait ${pids[0]} || rc=1; pids=("${pids[@]:1}"); fi
done; done; done
for p in "${pids[@]}"; do wait $p || rc=1; done
[ $rc -eq 0 ] || fail "heads (runs/d244_long/heads_*.log)"
for step in score report; do
  say "d244_long: $step"
  $PY -u $S $step < /dev/null > runs/d244_long/$step.log 2>&1 || fail "$step (runs/d244_long/$step.log)"
done
$PY scripts/power_mode.py efficiency < /dev/null >> runs/d244_long/power.log 2>&1; say "d244_long: power mode -> efficiency ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
say "d244_long: done"
