#!/bin/bash
# Fresh evaluation draws for D-247's stage-2 confirmation (data only; nothing scored): D-223's evaluation clips with a
# new seed (5248, 1,500 draws, the same generator and settings), then D-236's three moving-f0 versions of them.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
PY=./.venv/Scripts/python.exe
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d248_render $*"; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export D223_CACHE=cache/d248/d223 D223_SEED_EVAL=5248 D223_NEVAL=1500 D223_NTRAIN=0 D223_WORKERS=12
export D236_CACHE=cache/d248/d236 D236_WORKERS=12
mkdir -p runs/d248 cache/d248
say "d248_render: D-223 evaluation clips, seed 5248"
$PY -u scripts/analysis/d223_area_pulse_probe.py render < /dev/null > runs/d248/render_d223.log 2>&1 || fail "d223 render"
say "d248_render: D-236 moving versions"
$PY -u scripts/analysis/d236_moving_f0.py render < /dev/null > runs/d248/render_d236.log 2>&1 || fail "d236 render"
say "d248_render: done"
