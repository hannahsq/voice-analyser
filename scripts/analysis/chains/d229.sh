#!/bin/bash
# D-229: the derivative + level and area heads (three inputs in parallel), re-render scoring (reported)
# and report. All CPU (balanced). Every step skips what exists. Reads D-223 to D-228 caches.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d229 $*"; ./.venv/Scripts/python.exe scripts/power_mode.py efficiency < /dev/null > /dev/null; exit 1; }
export D229_WORKERS=28 D229_THREADS=10 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset D229_CACHE D229_REP D229_EPOCHS D229_SMOKE_N
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d229_derivative_head.py
O=cache/d229
mkdir -p runs/d229 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
say "d229: heads"
pids=()
for inp in KT H_bi1 H_bi2; do
  $PY -u $S heads $inp < /dev/null > runs/d229/heads_$inp.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p || fail "heads (runs/d229/heads_*.log)"; done
for step in score report; do
  say "d229: $step"
  $PY -u $S $step < /dev/null > runs/d229/$step.log 2>&1 || fail "$step (runs/d229/$step.log)"
done
mkdir -p reports/analysis/d229 && cp $O/synth_commit.txt reports/analysis/d229/
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d229: done"
