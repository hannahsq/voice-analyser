#!/bin/bash
# D-226: prep (complex targets), the S+P and L+S+P heads (three inputs in parallel), re-render scoring (D-225's heads
# included) and report. All CPU (balanced). Every step skips what exists. Reads D-223's, D-224's and D-225's caches.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d226 $*"; ./.venv/Scripts/python.exe scripts/power_mode.py efficiency < /dev/null > /dev/null; exit 1; }
export D226_WORKERS=28 D226_THREADS=10 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset D226_CACHE D226_REP D226_EPOCHS D226_SMOKE_N
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d226_phase_pulse_head.py
O=cache/d226
mkdir -p runs/d226 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
say "d226: prep"
$PY -u $S prep < /dev/null > runs/d226/prep.log 2>&1 || fail "prep (runs/d226/prep.log)"
say "d226: heads"
pids=()
for inp in KT H_bi1 H_bi2; do
  $PY -u $S heads $inp < /dev/null > runs/d226/heads_$inp.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p || fail "heads (runs/d226/heads_*.log)"; done
for step in score report; do
  say "d226: $step"
  $PY -u $S $step < /dev/null > runs/d226/$step.log 2>&1 || fail "$step (runs/d226/$step.log)"
done
mkdir -p reports/analysis/d226 && cp $O/synth_commit.txt reports/analysis/d226/
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d226: done"
