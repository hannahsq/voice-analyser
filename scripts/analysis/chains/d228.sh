#!/bin/bash
# D-228: the unnormalised, PCA, MAE and flow-input heads (three inputs in parallel), re-render scoring (reported)
# and report. All CPU (balanced). Every step skips what exists. Reads D-223 to D-227 caches.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d228 $*"; ./.venv/Scripts/python.exe scripts/power_mode.py efficiency < /dev/null > /dev/null; exit 1; }
export D228_WORKERS=28 D228_THREADS=10 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset D228_CACHE D228_REP D228_EPOCHS D228_SMOKE_N
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d228_unnormalised_head.py
O=cache/d228
mkdir -p runs/d228 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
say "d228: heads"
pids=()
for inp in KT H_bi1 H_bi2; do
  $PY -u $S heads $inp < /dev/null > runs/d228/heads_$inp.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p || fail "heads (runs/d228/heads_*.log)"; done
for step in score report; do
  say "d228: $step"
  $PY -u $S $step < /dev/null > runs/d228/$step.log 2>&1 || fail "$step (runs/d228/$step.log)"
done
mkdir -p reports/analysis/d228 && cp $O/synth_commit.txt reports/analysis/d228/
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d228: done"
