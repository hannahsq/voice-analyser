#!/bin/bash
# D-231: phase-feature ridge probes (CPU only): self-test, features (pool; about 5 min), probe and report (a few min).
# Every step skips what exists. Reads D-223 to D-228's caches.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d231 $*"; ./.venv/Scripts/python.exe scripts/power_mode.py efficiency < /dev/null > /dev/null; exit 1; }
export D231_WORKERS=16 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset D231_CACHE D231_REP D231_SMOKE_N
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d231_phase_feature_probe.py
O=cache/d231
mkdir -p runs/d231 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
say "d231: selftest"
$PY -u $S selftest < /dev/null > runs/d231/selftest.log 2>&1 || fail "selftest (runs/d231/selftest.log)"
say "d231: feats"
$PY -u $S feats < /dev/null > runs/d231/feats.log 2>&1 || fail "feats (runs/d231/feats.log)"
say "d231: probe"
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 $PY -u $S probe < /dev/null > runs/d231/probe.log 2>&1 \
  || fail "probe (runs/d231/probe.log)"
mkdir -p reports/analysis/d231 && cp $O/synth_commit.txt reports/analysis/d231/
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d231: done"
