#!/bin/bash
# D-248 (D-247's stage 2): D-247's chosen arm's 80-epoch checkpoints on the fresh draws; estimates, score, report.
# Waits for d248_prep and d247.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
PY=./.venv/Scripts/python.exe
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d248 $*"; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
C=cache/d248
export D223_CACHE=$C/d223 D223_SEED_EVAL=5248 D223_NEVAL=1500 D223_NTRAIN=0
export D224_CACHE=$C/d224 D225_CACHE=$C/d225 D233_CACHE=$C/d233 D234_CACHE=$C/d234 D235_CACHE=$C/d235
export D236_CACHE=$C/d236 D243_CACHE=$C/d243 D243_WORKERS=12
unset D223_SMOKE_N D243_SMOKE_N D247_CURVE
until grep -q "d248_prep: done\|FAILED: d248_prep" $LOG && grep -q "d247: done\|FAILED: d247" $LOG; do sleep 60; done
grep -q "FAILED: d248_prep\|FAILED: d247" $LOG && fail "a prerequisite failed"
S=scripts/analysis/d248_fresh_confirm.py
say "d248: estimate"
$PY -u $S estimate < /dev/null > runs/d248/estimate.log 2>&1 || fail "estimate (runs/d248/estimate.log)"
say "d248: score"
$PY -u $S score < /dev/null > runs/d248/score.log 2>&1 || fail "score (runs/d248/score.log)"
$PY -u $S report < /dev/null > runs/d248/report.log 2>&1 || fail "report (runs/d248/report.log)"
say "d248: done"
