#!/bin/bash
# D-225: prep and the harmonic-balance check, the heads (three inputs in parallel), re-render scoring and report. All
# CPU (balanced). Every step skips what exists. Reads D-223's and D-224's caches.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d225 $*"; ./.venv/Scripts/python.exe scripts/power_mode.py efficiency < /dev/null > /dev/null; exit 1; }
export D225_WORKERS=28 D225_THREADS=10 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d225_hb_pulse_head.py
O=cache/d225
mkdir -p runs/d225 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
for step in prep hbcheck; do
  say "d225: $step"
  $PY -u $S $step < /dev/null > runs/d225/$step.log 2>&1 || fail "$step (runs/d225/$step.log)"
done
say "d225: heads"
pids=()
for inp in KT H_bi1 H_bi2; do
  $PY -u $S heads $inp < /dev/null > runs/d225/heads_$inp.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p || fail "heads (runs/d225/heads_*.log)"; done
for step in score report; do
  say "d225: $step"
  $PY -u $S $step < /dev/null > runs/d225/$step.log 2>&1 || fail "$step (runs/d225/$step.log)"
done
mkdir -p reports/analysis/d225 && cp $O/synth_commit.txt reports/analysis/d225/
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d225: done"
