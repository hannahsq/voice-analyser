#!/bin/bash
# D-227: true areas, the true-target L heads (three inputs in parallel), re-render scoring at the true pressure
# and report. All CPU (balanced). Every step skips what exists. Reads D-223's, D-224's and D-225's caches.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d227 $*"; ./.venv/Scripts/python.exe scripts/power_mode.py efficiency < /dev/null > /dev/null; exit 1; }
export D227_WORKERS=28 D227_THREADS=10 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset D227_CACHE D227_REP D227_EPOCHS D227_SMOKE_N
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d227_true_area_head.py
O=cache/d227
mkdir -p runs/d227 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
say "d227: truth"
$PY -u $S truth < /dev/null > runs/d227/truth.log 2>&1 || fail "truth (runs/d227/truth.log)"
say "d227: heads"
pids=()
for inp in KT H_bi1 H_bi2; do
  $PY -u $S heads $inp < /dev/null > runs/d227/heads_$inp.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p || fail "heads (runs/d227/heads_*.log)"; done
for step in score report; do
  say "d227: $step"
  $PY -u $S $step < /dev/null > runs/d227/$step.log 2>&1 || fail "$step (runs/d227/$step.log)"
done
mkdir -p reports/analysis/d227 && cp $O/synth_commit.txt reports/analysis/d227/
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d227: done"
