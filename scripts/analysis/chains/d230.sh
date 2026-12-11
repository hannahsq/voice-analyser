#!/bin/bash
# D-230: banded soft-DTW heads against MAE (every input and arm in parallel; the soft-DTW arms take about an hour),
# re-render scoring (reported) and report. All CPU (balanced). Every step skips what exists. Reads D-223 to D-229 caches.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d230 $*"; ./.venv/Scripts/python.exe scripts/power_mode.py efficiency < /dev/null > /dev/null; exit 1; }
export D230_WORKERS=28 D230_THREADS=5 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset D230_CACHE D230_REP D230_EPOCHS D230_SMOKE_N
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d230_shift_tolerant_head.py
O=cache/d230
mkdir -p runs/d230 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
say "d230: heads"
pids=()
for inp in KT H_bi1 H_bi2; do
  for arm in A A2 S4 S8; do
    $PY -u $S heads $inp $arm < /dev/null > runs/d230/heads_${inp}_$arm.log 2>&1 &
    pids+=($!)
  done
done
for p in "${pids[@]}"; do wait $p || fail "heads (runs/d230/heads_*.log)"; done
for step in score report; do
  say "d230: $step"
  $PY -u $S $step < /dev/null > runs/d230/$step.log 2>&1 || fail "$step (runs/d230/$step.log)"
done
mkdir -p reports/analysis/d230 && cp $O/synth_commit.txt reports/analysis/d230/
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d230: done"
