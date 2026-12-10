#!/usr/bin/env bash
# D-217: the reconstruction loss on B's trunk against 5b's. Part A (GPU scan) and Part B (CPU paths) side by side, then the report.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d217 $*; stopping"; exit 1; }
export MIOPEN_FIND_MODE=FAST
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d217_recon_trunks.py
say "d217: start (GPU scan beside CPU paths)"
( [ -s cache/d217/path_d211_b_s2_b20k.npz ] || $PY $S path > runs/d217_path.log 2>&1; echo "exit $?" >> runs/d217_path.log ) &
[ -s cache/d217/scan.npz ] || VA_DEVICE=cuda $PY $S scan > runs/d217_scan.log 2>&1 || fail "scan"
say "d217: GPU free"
wait
grep -q "^exit 0" runs/d217_path.log || [ -s cache/d217/path_d211_b_s2_b20k.npz ] || fail "path (runs/d217_path.log)"
[ -s reports/analysis/d217/d217.txt ] || $PY $S report > runs/d217_report.log 2>&1 || fail "report"
say "d217: done"
