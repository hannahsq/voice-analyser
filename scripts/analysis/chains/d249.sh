#!/bin/bash
# D-249: the close-vowel tract prior. Render (CPU), trunk features (GPU) alongside labels and emulator draws (CPU),
# emulator and heads (GPU), D-203's synthetic check, then E1 (D-246) and D-241's tract leg rerun with the new heads,
# the formant diagnosis and the report. Every step skips what exists.
set -u
cd /c/github/voice-analyser
LOG=${D249_LOG:-runs/orchestrator.log}
PY=./.venv/Scripts/python.exe
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { $PY scripts/power_mode.py efficiency < /dev/null > /dev/null 2>&1; say "FAILED: d249 $*"; exit 1; }
export MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
C=${D249_CACHE:-cache/d249}; R=${D249_REP:-reports/analysis/d249}; RL=${D249_RUNS:-runs/d249}
export D222_CACHE=$C/d222
S=scripts/analysis/d249_close_prior.py
mkdir -p $RL $R
git -C ../voice-analyser-synth rev-parse HEAD > $R/synth_commit.txt
$PY scripts/power_mode.py balanced < /dev/null > /dev/null 2>&1; say "d249: power mode -> balanced ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
say "d249: render"
D203_WORKERS=24 $PY -u $S render < /dev/null > $RL/render.log 2>&1 || fail "render ($RL/render.log)"
say "d249: features (GPU) with labels and emudata (CPU)"
$PY -u $S features < /dev/null > $RL/features.log 2>&1 &
FP=$!
$PY -u $S labels < /dev/null > $RL/labels.log 2>&1 || fail "labels ($RL/labels.log)"
$PY -u $S emudata < /dev/null > $RL/emudata.log 2>&1 || fail "emudata ($RL/emudata.log)"
wait $FP || fail "features ($RL/features.log)"
for step in emutrain heads synth; do
  say "d249: $step"
  $PY -u $S $step < /dev/null > $RL/$step.log 2>&1 || fail "$step ($RL/$step.log)"
done
for step in score report; do
  say "d249: e1 $step"
  D246_CACHE=$C/d246 D246_REP=$R/e1 $PY -u scripts/analysis/d246_real_round_trip.py $step < /dev/null > $RL/e1_$step.log 2>&1 || fail "e1 $step ($RL/e1_$step.log)"
done
for step in score report; do
  say "d249: d241 $step"
  D241_CACHE=$C/d241 D241_REP=$R/d241 $PY -u scripts/analysis/d241_moving_tract.py $step < /dev/null > $RL/d241_$step.log 2>&1 || fail "d241 $step ($RL/d241_$step.log)"
done
say "d249: formants"
$PY -u scripts/analysis/d246_diag_formants.py < /dev/null 2> $RL/formants.err | grep -v Warn > $R/formants.txt || fail "formants ($RL/formants.err)"
say "d249: report"
$PY -u $S report < /dev/null > $RL/report.log 2>&1 || fail "report ($RL/report.log)"
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null 2>&1; say "d249: power mode -> efficiency ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
say "d249: done"
