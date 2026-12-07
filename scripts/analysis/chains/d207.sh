#!/usr/bin/env bash
# D-207: the body-cover scan and picks (CPU), the cascade, tube and body-cover clips with their truths (CPU), the stores'
# tracker on them (GPU, short bursts), the fits (CPU), the real voices (CPU), the report. Every step skips what exists.
# Run a copy (runs/chains/).
set -u
cd /c/github/voice-analyser
export VA_DEVICE=cuda MIOPEN_FIND_MODE=FAST
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d207 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d207_source_labels.py
O=cache/d207
mkdir -p runs/d207 $O
{ git -C ../voice-analyser-synth rev-parse HEAD; echo "d180-bodycover $(git -C ../voice-analyser-synth-bodycover rev-parse HEAD)"; } > $O/synth_commit.txt
for step in bcscan clips track fit real report; do
  say "d207: $step"
  $PY -X utf8 -u $S $step $O > runs/d207/$step.log 2>&1 || fail "$step (runs/d207/$step.log)"
  if [ "$step" = track ]; then say "d207: GPU free"; fi
done
mkdir -p reports/analysis/d207 && cp $O/d207.txt $O/d207.json $O/clip_rows.json $O/bc_settings.json $O/synth_commit.txt reports/analysis/d207/
say "d207: done"
