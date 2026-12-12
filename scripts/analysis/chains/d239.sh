#!/bin/bash
# D-239: D-238 with every Saarbrücken clip's polarity inverted. Phase features and report (CPU); D-238's trunk pass is
# reused (VQT power is sign-invariant). Every step skips what exists.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d239 $*"; exit 1; }
export D238_POLARITY=-1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
unset D238_SMOKE_N D238_REP D238_MAX_S
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d238_real_voice_oq.py
[ -f cache/d238/trunk.npz ] || fail "D-238's trunk pass (cache/d238/trunk.npz) is missing"
mkdir -p runs/d239
for step in feats report; do
  say "d239: $step"
  $PY -u $S $step < /dev/null > runs/d239/$step.log 2>&1 || fail "$step (runs/d239/$step.log)"
done
say "d239: done"
