#!/usr/bin/env bash
# D-190 (amendment 1): two arms of interactive-tube renders with D-193's load, each with its uncoupled render (CPU),
# the checks (CPU; stops if check 2 fails or check 1's clips aren't yet heard), teacher v3 features (GPU in short
# bursts), scoring (CPU). Every step skips what exists. Run a copy (runs/chains/), not this file.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d190 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d190_tube_source.py
O=cache/d190
mkdir -p runs/d190 $O
[ "$(git -C ../voice-analyser-synth branch --show-current)" = "main" ] || fail "synth clone not on main"
git -C ../voice-analyser-synth merge-base --is-ancestor 97e70a9 HEAD || fail "synth main predates 97e70a9 (D-193)"
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
say "d190: render two arms with uncoupled renders (CPU)"
$PY -u $S render $O > runs/d190/render.log 2>&1 || fail "render (runs/d190/render.log)"
say "d190: checks (CPU)"
$PY -u $S checks $O > runs/d190/checks.log 2>&1 || fail "checks not passed or clips to hear: stopped before scoring (runs/d190/checks.log)"
say "d190: GPU features (teacher v3)"
MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda $PY -u $S features $O > runs/d190/features.log 2>&1 || fail "features (runs/d190/features.log)"
say "d190: GPU free; score (CPU)"
$PY -u $S score $O > runs/d190/score.log 2>&1 || fail "score (runs/d190/score.log)"
mkdir -p reports/analysis/d190 && cp $O/d190.txt $O/checks.txt $O/synth_commit.txt reports/analysis/d190/
say "d190: done"
