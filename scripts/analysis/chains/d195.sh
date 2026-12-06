#!/usr/bin/env bash
# D-195: four arms of cascade renders (CPU), the checks (CPU; stops if check 2 fails or check 1's clips aren't yet
# heard), teacher v3 features (GPU in short bursts), scoring (CPU). Every step skips what exists. Run a copy
# (runs/chains/), not this file.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d195 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d195_cascade_source.py
O=cache/d195
mkdir -p runs/d195 $O
[ "$(git -C ../voice-analyser-synth branch --show-current)" = "main" ] || fail "synth clone not on main"
git -C ../voice-analyser-synth merge-base --is-ancestor f462d8e HEAD || fail "synth main predates f462d8e (D-195's option)"
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
say "d195: render four arms (CPU)"
$PY -u $S render $O > runs/d195/render.log 2>&1 || fail "render (runs/d195/render.log)"
say "d195: checks (CPU)"
$PY -u $S checks $O > runs/d195/checks.log 2>&1 || fail "checks not passed or clips to hear: stopped before scoring (runs/d195/checks.log)"
say "d195: GPU features (teacher v3)"
MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda $PY -u $S features $O > runs/d195/features.log 2>&1 || fail "features (runs/d195/features.log)"
say "d195: GPU free; score (CPU)"
$PY -u $S score $O > runs/d195/score.log 2>&1 || fail "score (runs/d195/score.log)"
mkdir -p reports/analysis/d195 && cp $O/d195.txt $O/checks.txt $O/synth_commit.txt reports/analysis/d195/
say "d195: done"
