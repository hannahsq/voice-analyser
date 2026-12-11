#!/bin/bash
# D-233: D-232's phase heads with the phase features at each trunk's own f0. The GPU f0 pass ran as feasibility check
# (i) (cache/d233/f0_*.npz) and is skipped if present. Features (CPU pool), heads (CPU, in parallel), scoring
# (reported) and report. Every step skips what exists. Reads D-223 to D-232's caches.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d233 $*"; ./.venv/Scripts/python.exe scripts/power_mode.py efficiency < /dev/null > /dev/null; exit 1; }
export D233_WORKERS=16 D232_THREADS=5 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MIOPEN_FIND_MODE=FAST
unset D233_CACHE D233_REP D233_SMOKE_N D232_CACHE D232_EPOCHS
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d233_estimated_f0.py
O=cache/d233
mkdir -p runs/d233 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
for step in f0 feats; do
  say "d233: $step"
  $PY -u $S $step < /dev/null > runs/d233/$step.log 2>&1 || fail "$step (runs/d233/$step.log)"
done
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
say "d233: heads"
pids=()
for inp in H_bi1 H_bi2; do
  for arm in PD PD2 ALL; do
    $PY -u $S heads $inp $arm < /dev/null > runs/d233/heads_${inp}_$arm.log 2>&1 &
    pids+=($!)
  done
done
for p in "${pids[@]}"; do wait $p || fail "heads (runs/d233/heads_*.log)"; done
for step in score report; do
  say "d233: $step"
  $PY -u $S $step < /dev/null > runs/d233/$step.log 2>&1 || fail "$step (runs/d233/$step.log)"
done
mkdir -p reports/analysis/d233 && cp $O/synth_commit.txt reports/analysis/d233/
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d233: done"
