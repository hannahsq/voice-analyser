#!/bin/bash
# D-237: phase heads trained through random microphone-like high-passes. Filtered features (CPU pool), heads (CPU,
# serial within the script), report. Every step skips what exists. Reads D-223 to D-235's caches and D-238's
# pre-registration heads (cache/d238/heads).
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d237 $*"; ./.venv/Scripts/python.exe scripts/power_mode.py efficiency < /dev/null > /dev/null; exit 1; }
export D237_WORKERS=16 D232_THREADS=5 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset D237_CACHE D237_REP D237_SMOKE_N
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d237_channel_aug.py
O=cache/d237
mkdir -p runs/d237 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
for step in "feats train" "feats eval" heads report; do
  say "d237: $step"
  $PY -u $S $step < /dev/null > "runs/d237/${step// /_}.log" 2>&1 || fail "$step (runs/d237/${step// /_}.log)"
done
mkdir -p reports/analysis/d237 && cp $O/synth_commit.txt reports/analysis/d237/
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d237: done"
