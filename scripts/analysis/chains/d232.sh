#!/bin/bash
# D-232: D-229's best head on H with D-231's phase features (every input and arm in parallel, a few minutes each),
# re-render scoring (reported) and report. All CPU (balanced). Every step skips what exists. Reads D-223 to D-231's caches.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d232 $*"; ./.venv/Scripts/python.exe scripts/power_mode.py efficiency < /dev/null > /dev/null; exit 1; }
export D232_WORKERS=24 D232_THREADS=5 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset D232_CACHE D232_REP D232_EPOCHS D232_SMOKE_N
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d232_phase_input_head.py
O=cache/d232
mkdir -p runs/d232 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
say "d232: heads"
pids=()
for inp in H_bi1 H_bi2; do
  for arm in A A2 PD PD2 ALL; do
    $PY -u $S heads $inp $arm < /dev/null > runs/d232/heads_${inp}_$arm.log 2>&1 &
    pids+=($!)
  done
done
$PY -u $S heads M < /dev/null > runs/d232/heads_M.log 2>&1 &
pids+=($!)
for p in "${pids[@]}"; do wait $p || fail "heads (runs/d232/heads_*.log)"; done
for step in score report; do
  say "d232: $step"
  $PY -u $S $step < /dev/null > runs/d232/$step.log 2>&1 || fail "$step (runs/d232/$step.log)"
done
mkdir -p reports/analysis/d232 && cp $O/synth_commit.txt reports/analysis/d232/
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d232: done"
