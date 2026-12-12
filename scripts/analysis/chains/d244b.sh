#!/bin/bash
# D-244 (restarted three heads wide, 2026-12-12): was the pulse head held back by how it was optimised? Stage 1 (C, W1, W3, W10) and stage 2 (A, at the rate
# `select` picks) on the GPU, three heads at a time; scoring on the CPU pool; report. Every step skips what exists.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
PY=./.venv/Scripts/python.exe
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { $PY scripts/power_mode.py efficiency < /dev/null > /dev/null 2>&1; say "FAILED: d244 $*"; exit 1; }
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 D243_THREADS=2 VA_DEVICE=cuda MIOPEN_FIND_MODE=FAST
export D243_CACHE=cache/d244 D244_REP=reports/analysis/d244
unset D243_SMOKE_N D244_EPOCHS D244_C_MAX D244_DEVICE
S=scripts/analysis/d244_optimisation.py
mkdir -p runs/d244
until [ -f cache/d244/head_bi2_C_LS1_s243.npz ] && [ -f cache/d244/head_bi2_C_LS1_s244.npz ]; do grep -q "FAILED: d244" "$LOG" && exit 1; sleep 30; done
say "d244: restarted three heads wide (the first chain's two running heads finished)"
$PY scripts/power_mode.py balanced < /dev/null >> runs/d244/power.log 2>&1; say "d244: power mode -> balanced ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
$PY -u $S prep < /dev/null > runs/d244/prep.log 2>&1 || fail "prep (runs/d244/prep.log)"
run_pairs() {  # run "arm loss tk seed" jobs three at a time
  local rc=0 pids=() j
  for j in "$@"; do
    set -- $j
    [ -f cache/d244/head_$3_$1_$2_s$4.npz ] && continue  # finished: skip, so its log isn't truncated
    $PY -u $S heads $1 $2 $3 $4 < /dev/null > runs/d244/heads_$3_$1_$2_s$4.log 2>&1 &
    pids+=($!)
    if [ ${#pids[@]} -ge 3 ]; then
      wait ${pids[0]} || rc=1
      pids=("${pids[@]:1}")
    fi
  done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  return $rc
}
jobs1=()
for tk in bi1 bi2; do for s in 243 244; do jobs1+=("C LS1 $tk $s"); done; done
for a in W1 W3 W10; do for lo in LS1 S; do for tk in bi1 bi2; do for s in 243 244; do jobs1+=("$a $lo $tk $s"); done; done; done; done
say "d244: stage 1 (${#jobs1[@]} heads, three at a time on the GPU)"
run_pairs "${jobs1[@]}" || fail "stage 1 (runs/d244/heads_*.log)"
$PY -u $S select < /dev/null > runs/d244/select.log 2>&1 || fail "select (runs/d244/select.log)"
say "d244: selected $(tr -d '\n ' < cache/d244/select.json | cut -c1-80)"
jobs2=()
for lo in LS1 S; do for tk in bi1 bi2; do for s in 243 244; do jobs2+=("A $lo $tk $s"); done; done; done
say "d244: stage 2 (${#jobs2[@]} heads)"
run_pairs "${jobs2[@]}" || fail "stage 2 (runs/d244/heads_*.log)"
for step in score report; do
  say "d244: $step"
  $PY -u $S $step < /dev/null > runs/d244/$step.log 2>&1 || fail "$step (runs/d244/$step.log)"
done
$PY scripts/power_mode.py efficiency < /dev/null >> runs/d244/power.log 2>&1; say "d244: power mode -> efficiency ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
say "d244: done"
