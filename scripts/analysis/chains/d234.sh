#!/bin/bash
# D-234: D-233's PDe arm with phase distortion from short frames (4 estimated periods). Features (CPU pool),
# heads (CPU, in parallel), scoring (reported) and report. Every step skips what exists. Reads D-223 to D-233's caches.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d234 $*"; ./.venv/Scripts/python.exe scripts/power_mode.py efficiency < /dev/null > /dev/null; exit 1; }
export D234_WORKERS=16 D232_THREADS=5 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MIOPEN_FIND_MODE=FAST
unset D234_CACHE D234_REP D234_SMOKE_N D232_CACHE D232_EPOCHS
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d234_short_frames.py
O=cache/d234
mkdir -p runs/d234 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
for step in feats; do
  say "d234: $step"
  $PY -u $S $step < /dev/null > runs/d234/$step.log 2>&1 || fail "$step (runs/d234/$step.log)"
done
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
say "d234: heads"
pids=()
for inp in H_bi1 H_bi2; do
  for arm in PD PD2; do
    $PY -u $S heads $inp $arm < /dev/null > runs/d234/heads_${inp}_$arm.log 2>&1 &
    pids+=($!)
  done
done
for p in "${pids[@]}"; do wait $p || fail "heads (runs/d234/heads_*.log)"; done
for step in score report; do
  say "d234: $step"
  $PY -u $S $step < /dev/null > runs/d234/$step.log 2>&1 || fail "$step (runs/d234/$step.log)"
done
mkdir -p reports/analysis/d234 && cp $O/synth_commit.txt reports/analysis/d234/
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d234: done"
