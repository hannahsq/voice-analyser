#!/bin/bash
# D-247: output normalisation x excess-path-length penalty (K, KT, U, UT) on W1L's recipe, 80 epochs, two seeds, both
# trunks: 16 heads on the GPU three at a time; checkpoints in runs/d247/ckpt; scoring on the CPU pool. Skips what exists.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
PY=./.venv/Scripts/python.exe
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { $PY scripts/power_mode.py efficiency < /dev/null > /dev/null 2>&1; say "FAILED: d247 $*"; exit 1; }
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 D243_THREADS=2 VA_DEVICE=cuda MIOPEN_FIND_MODE=FAST
export D243_CACHE=cache/d247 D247_REP=reports/analysis/d247
unset D243_SMOKE_N D247_EPOCHS D247_CURVE D247_CKPT D247_DEVICE
S=scripts/analysis/d247_norm_tv.py
mkdir -p runs/d247
$PY scripts/power_mode.py balanced < /dev/null >> runs/d247/power.log 2>&1; say "d247: power mode -> balanced ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
$PY -u $S prep < /dev/null > runs/d247/prep.log 2>&1 || fail "prep"
say "d247: heads (16, three at a time on the GPU)"
rc=0; pids=()
for a in K KT U UT; do for tk in bi1 bi2; do for s in 243 244; do
  [ -f cache/d247/head_${tk}_${a}_s${s}.npz ] && continue
  $PY -u $S heads $a $tk $s < /dev/null > runs/d247/heads_${tk}_${a}_s${s}.log 2>&1 &
  pids+=($!)
  if [ ${#pids[@]} -ge 3 ]; then wait ${pids[0]} || rc=1; pids=("${pids[@]:1}"); fi
done; done; done
for p in "${pids[@]}"; do wait $p || rc=1; done
[ $rc -eq 0 ] || fail "heads (runs/d247/heads_*.log)"
for step in score report; do
  say "d247: $step"
  $PY -u $S $step < /dev/null > runs/d247/$step.log 2>&1 || fail "$step (runs/d247/$step.log)"
done
$PY scripts/power_mode.py efficiency < /dev/null >> runs/d247/power.log 2>&1; say "d247: power mode -> efficiency ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
say "d247: done"
