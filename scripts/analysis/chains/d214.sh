#!/usr/bin/env bash
# D-214 (amendments 1-2): the rest of the teacher features (the static control), Parakeet's features, then D_h/D_a
# and the four discriminators (D_h, D_p, D_h2, D_p2). GPU, sequential, alongside D-211's training (Hannah, 2026-12-09).
# Every step skips what exists. Run a copy (runs/chains/).
set -u
cd /c/github/voice-analyser
export VA_DEVICE=cuda MIOPEN_FIND_MODE=FAST
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d214 $*"; exit 1; }
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d214_bodycover_realness.py
O=cache/d214
mkdir -p runs/d214 $O
say "d214: start (GPU, beside d211)"
for step in features pfeatures; do
  say "d214: $step"
  $PY -X utf8 -u $S $step $O >> runs/d214/$step.log 2>&1 || fail "$step (runs/d214/$step.log)"
done
if ! grep -q stK_lf_clean $O/d214.txt 2>/dev/null; then
  say "d214: score"
  $PY -X utf8 -u $S score $O > runs/d214/score.log 2>&1 || fail "score (runs/d214/score.log)"
fi
if [ ! -f $O/d214_amend2.txt ]; then
  say "d214: score4"
  $PY -X utf8 -u $S score4 $O > runs/d214/score4.log 2>&1 || fail "score4 (runs/d214/score4.log)"
fi
say "d214: GPU free"
mkdir -p reports/analysis/d214 && cp $O/d214.txt $O/d214.json $O/d214_amend2.txt $O/d214_amend2.json reports/analysis/d214/
say "d214: done"
