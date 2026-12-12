#!/bin/bash
# D-250: close-vowel F1 from B+I's frozen features or the tract head. Render fresh close-prior clips (CPU), trunk
# features (GPU) alongside plain spectra (CPU), the readers (GPU), scoring and the report. Every step skips what exists.
set -u
cd /c/github/voice-analyser
LOG=${D250_LOG:-runs/orchestrator.log}
PY=./.venv/Scripts/python.exe
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { $PY scripts/power_mode.py efficiency < /dev/null > /dev/null 2>&1; say "FAILED: d250 $*"; exit 1; }
export MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RL=${D250_RUNS:-runs/d250}
S=scripts/analysis/d250_close_f1_probe.py
mkdir -p $RL
$PY scripts/power_mode.py balanced < /dev/null > /dev/null 2>&1; say "d250: power mode -> balanced ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
say "d250: render"
D203_WORKERS=24 $PY -u $S render < /dev/null > $RL/render.log 2>&1 || fail "render ($RL/render.log)"
say "d250: features (GPU) with spectra (CPU)"
$PY -u $S features < /dev/null > $RL/features.log 2>&1 &
FP=$!
$PY -u $S spectra < /dev/null > $RL/spectra.log 2>&1 || fail "spectra ($RL/spectra.log)"
wait $FP || fail "features ($RL/features.log)"
for step in train score report; do
  say "d250: $step"
  $PY -u $S $step < /dev/null > $RL/$step.log 2>&1 || fail "$step ($RL/$step.log)"
done
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null 2>&1; say "d250: power mode -> efficiency ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
say "d250: done"
