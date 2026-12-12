#!/bin/bash
# D-238: the phase heads' open quotient against the EGG's on Saarbrücken's healthy dev vowels. Trunk pass (GPU),
# phase features and EGG reference (CPU), report. Every step skips what exists. Reads cache/d238/heads (current heads,
# both initialisations) and cache/d237/heads (D-237's augmented heads).
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d238 $*"; ./.venv/Scripts/python.exe scripts/power_mode.py efficiency < /dev/null > /dev/null; exit 1; }
export VA_DEVICE=cuda MIOPEN_FIND_MODE=FAST OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
unset D238_SMOKE_N D238_REP D238_MAX_S
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d238_real_voice_oq.py
mkdir -p runs/d238 cache/d238
git -C ../voice-analyser-synth rev-parse HEAD > cache/d238/synth_commit.txt
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
for step in trunk feats report; do
  say "d238: $step"
  $PY -u $S $step < /dev/null > runs/d238/$step.log 2>&1 || fail "$step (runs/d238/$step.log)"
done
mkdir -p reports/analysis/d238 && cp cache/d238/synth_commit.txt reports/analysis/d238/
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d238: done"
