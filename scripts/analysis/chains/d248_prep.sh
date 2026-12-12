#!/bin/bash
# D-248's pipeline feasibility (D-247: "Stage 2's pipeline gets its own feasibility check: each step accepts a new seed
# and cache path"): every feature and trunk pass on the fresh draws, unchanged, with redirected caches. No head is applied
# and nothing is scored here; estimates and scoring run in chains/d248.sh after D-248 is registered.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
PY=./.venv/Scripts/python.exe
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d248_prep $*"; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda
C=cache/d248
export D223_CACHE=$C/d223 D223_SEED_EVAL=5248 D223_NEVAL=1500 D223_NTRAIN=0 D223_WORKERS=12
export D224_CACHE=$C/d224 D225_CACHE=$C/d225 D233_CACHE=$C/d233 D234_CACHE=$C/d234 D235_CACHE=$C/d235
export D236_CACHE=$C/d236 D243_CACHE=$C/d243
export D224_WORKERS=12 D225_WORKERS=12 D234_WORKERS=12 D235_WORKERS=12 D236_WORKERS=12 D243_WORKERS=12
unset D223_SMOKE_N D233_SMOKE_N D234_SMOKE_N D235_SMOKE_N D236_SMOKE_N D243_SMOKE_N
mkdir -p runs/d248
until grep -q "d248_render: done\|FAILED: d248_render" $LOG; do sleep 60; done
grep -q "FAILED: d248_render" $LOG && fail "render failed"
for s in trunk_h inputs f0_stat pds prep feats_stat f0_moving feats_moving truth; do
  say "d248_prep: $s"
  $PY -u scripts/analysis/d248_fresh_confirm.py stage $s < /dev/null > runs/d248/stage_$s.log 2>&1 || fail "$s (runs/d248/stage_$s.log)"
done
say "d248_prep: done"
