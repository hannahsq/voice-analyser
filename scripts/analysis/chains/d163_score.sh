#!/usr/bin/env bash
# D-163 (registered 2026-11-29), part 2: the scoring, after part 1 (d163.sh) is done. Closed-phase columns for v2's
# models (cache/m3w, PTDB-TUG's subset); the gold sets on dev, then the dev report; semi-private (one logged use) only
# if dev passes; the hard-case suite; the dropped formant on the CPU alongside; then the reading. Every step skips if
# its output exists.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d163 scoring $*; stopping"; exit 1; }
export MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda
PY=./.venv/Scripts/python.exe
SA=scripts/analysis
SW=cache/m3w
A="$PY -u $SA/d163_accept.py"
O=reports/analysis/d163
L=runs/d163_score

grep -q "d163: part 1 done" $LOG || fail "part 1 not done"
mkdir -p $L
V2=$($PY -c "import importlib.util as u; s=u.spec_from_file_location('a','$SA/d163_accept.py'); m=u.module_from_spec(s); s.loader.exec_module(m); print(' '.join(m.v2_models()[0]))") \
  || fail "v2 model list"
say "d163 scoring: start (v2: $V2)"

VA_DEVICE=cpu $A defect > $L/defect.log 2>&1 &
DEF=$!

for m in $V2; do
  grep -q "'$m'" <($PY -c "import numpy as np; print(list(np.load('$SW/ptdb_egg_sub.npz').files))") \
    || $PY -u $SA/add_model.py "$SW" $m runs/$m/ckpt_last.pt _sub > "$SW/add_sub_$m.log" 2>&1 || fail "closed phase $m"
done
$A gold dev > $L/gold_dev.log 2>&1 || fail "gold dev"
[ -s $O/gold_dev.json ] || VA_DEVICE=cpu $A report dev > $L/report_dev.log 2>&1 || fail "report dev"
if $PY -c "import json,sys; sys.exit(0 if json.load(open('$O/gold_dev.json'))['pass'] else 1)"; then
  say "d163 scoring: dev passes; semi-private use (logged in D-163)"
  $A gold semi > $L/gold_semi.log 2>&1 || fail "gold semi"
  [ -s $O/gold_semi.json ] || VA_DEVICE=cpu $A report semi > $L/report_semi.log 2>&1 || fail "report semi"
else
  say "d163 scoring: dev FAILS; semi-private not used"
fi
$A suite > $L/suite.log 2>&1 || fail "suite"
wait $DEF || fail "defect (runs/d163_score/defect.log)"
VA_DEVICE=cpu $A reading > $L/reading.log 2>&1 || fail "reading"
say "d163 scoring: done"
