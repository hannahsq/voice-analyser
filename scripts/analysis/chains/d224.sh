#!/bin/bash
# D-224: clip features (GPU, efficiency), then inputs, probes, re-render scoring and report (CPU, balanced). Every step
# skips what exists. Reads D-223's cache (cache/d223).
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d224 $*"; ./.venv/Scripts/python.exe scripts/power_mode.py efficiency < /dev/null > /dev/null; exit 1; }
export MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda D224_WORKERS=28
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d224_pulse_sources.py
O=cache/d224
mkdir -p runs/d224 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d224: features"
$PY -u $S features < /dev/null > runs/d224/features.log 2>&1 || fail "features (runs/d224/features.log)"
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
say "d224: inputs"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -u $S inputs < /dev/null > runs/d224/inputs.log 2>&1 || fail "inputs (runs/d224/inputs.log)"
say "d224: probes"
$PY -u $S probes < /dev/null > runs/d224/probes.log 2>&1 || fail "probes (runs/d224/probes.log)"
for step in score report; do
  say "d224: $step"
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -u $S $step < /dev/null > runs/d224/$step.log 2>&1 || fail "$step (runs/d224/$step.log)"
done
mkdir -p reports/analysis/d224 && cp $O/synth_commit.txt reports/analysis/d224/
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d224: done"
