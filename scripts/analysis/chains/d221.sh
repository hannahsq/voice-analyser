#!/bin/bash
# D-221: D-220's formant arm with E1 as trained (GPU heads, efficiency), report (CPU, balanced). D-220's arm L and null reused.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d221 $*"; ./.venv/Scripts/python.exe scripts/power_mode.py efficiency < /dev/null > /dev/null; exit 1; }
export MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda D220_WORKERS=28 D220_USE_E1=1 D220_REP=reports/analysis/d221
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d220_tract_emulator.py
mkdir -p runs/d221
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d221: heads"
$PY -u $S heads < /dev/null > runs/d221/heads.log 2>&1 || fail "heads (runs/d221/heads.log)"
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
say "d221: report"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -u $S report < /dev/null > runs/d221/report.log 2>&1 || fail "report (runs/d221/report.log)"
cp cache/d220/synth_commit.txt reports/analysis/d221/
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d221: done"
