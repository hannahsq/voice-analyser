#!/usr/bin/env bash
# D-198 part 1: references (KL and the tube, turbulence on and off; CPU), then the measures and the registered agreement
# (CPU; stops if the engines disagree). Parts 2 and 3 are added once part 1 is read. Every step skips what exists.
# Run a copy (runs/chains/), not this file.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d198 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d198_fitted_aspiration.py
O=cache/d198
mkdir -p runs/d198 $O
[ "$(git -C ../voice-analyser-synth branch --show-current)" = "main" ] || fail "synth clone not on main"
git -C ../voice-analyser-synth merge-base --is-ancestor abd1869 HEAD || fail "synth main predates abd1869 (labels=False)"
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
say "d198: part 1 references (CPU)"
$PY -u $S part1 $O > runs/d198/part1.log 2>&1 || fail "part 1 (runs/d198/part1.log)"
say "d198: part 1 report (CPU)"
$PY -u $S part1-report $O > runs/d198/part1_report.log 2>&1
rc=$?
mkdir -p reports/analysis/d198 && cp $O/part1.txt $O/part1.json $O/synth_commit.txt reports/analysis/d198/ 2>/dev/null
[ $rc -eq 0 ] || fail "part 1: KL and the tube disagree; stopped after part 1 as registered (reports/analysis/d198/part1.txt)"
say "d198: part 1 done (engines agree)"
