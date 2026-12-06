#!/usr/bin/env bash
# D-199 part 1: references (KL and the tube x LF / Rosenberg / CHIMERA, turbulence on and off; the gain rescale and its
# linearity spot check; CPU), then the per-source measures and combined targets (CPU). Part 2 (the fits and the held-out
# check) is added once part 1 is read. Every step skips what exists. Run a copy (runs/chains/), not this file.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d199 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d199_source_fitted_aspiration.py
O=cache/d199
mkdir -p runs/d199 $O
[ "$(git -C ../voice-analyser-synth branch --show-current)" = "main" ] || fail "synth clone not on main"
git -C ../voice-analyser-synth merge-base --is-ancestor 3bcd4a0 HEAD || fail "synth main predates 3bcd4a0 (LF off the line, turbulence on any pulse)"
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
say "d199: part 1 references (CPU)"
$PY -u $S part1 $O > runs/d199/part1.log 2>&1 || fail "part 1 (runs/d199/part1.log)"
say "d199: part 1 report (CPU)"
$PY -u $S part1-report $O > runs/d199/part1_report.log 2>&1 || fail "part 1 report (runs/d199/part1_report.log)"
mkdir -p reports/analysis/d199 && cp $O/part1.txt $O/part1.json $O/gains.json $O/spot.json $O/synth_commit.txt reports/analysis/d199/
say "d199: part 1 done"
