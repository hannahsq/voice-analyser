#!/usr/bin/env bash
# D-189: check 3's reference in KL's tract (CPU; amendment 2), two arms of KL renders (CPU), D-188's checks (CPU; stops
# if check 3 fails or check 1's clips aren't yet heard), teacher v3 features (GPU in short bursts), scoring (CPU).
# Every step skips what exists. Run a copy (runs/chains/), not this file. Needs voice-analyser-synth main at 209705c or later.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d189 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d189_source.py
O=cache/d189
mkdir -p runs/d189 $O
[ "$(git -C ../voice-analyser-synth branch --show-current)" = "main" ] || fail "synth clone not on main"
git -C ../voice-analyser-synth merge-base --is-ancestor 209705c HEAD || fail "synth main predates 209705c"
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
say "d189: check 3's reference (CPU; amendment 2)"
$PY -u $S reference $O > runs/d189/reference.log 2>&1 || fail "reference (runs/d189/reference.log)"
say "d189: render two arms (CPU)"
$PY -u $S render $O > runs/d189/render.log 2>&1 || fail "render (runs/d189/render.log)"
say "d189: registered checks (CPU)"
$PY -u $S checks $O > runs/d189/checks.log 2>&1 || fail "checks not passed or clips to hear: stopped before scoring (runs/d189/checks.log)"
say "d189: GPU features (teacher v3)"
MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda $PY -u $S features $O > runs/d189/features.log 2>&1 || fail "features (runs/d189/features.log)"
say "d189: GPU free; score (CPU)"
$PY -u $S score $O > runs/d189/score.log 2>&1 || fail "score (runs/d189/score.log)"
mkdir -p reports/analysis/d189 && cp $O/d189.txt $O/checks.txt $O/heard_notes.txt $O/turb_ref.json $O/synth_commit.txt reports/analysis/d189/
say "d189: done"
