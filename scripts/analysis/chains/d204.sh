#!/usr/bin/env bash
# D-204: Zeroth phone labels (minimal-pairs' alignment cache, then vendored MFA for the rest), the per-recording
# measure (real, null and recovery renders; CPU), the report. Every step skips what exists. Run a copy (runs/chains/).
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d204 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d204_piriform.py
O=cache/d204
mkdir -p runs/d204 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
for step in labels align measure report; do
  say "d204: $step"
  $PY -X utf8 -u $S $step $O > runs/d204/$step.log 2>&1 || fail "$step (runs/d204/$step.log)"
done
mkdir -p reports/analysis/d204 && cp $O/d204.txt $O/d204.json $O/speakers.csv $O/synth_commit.txt reports/analysis/d204/
say "d204: done"
