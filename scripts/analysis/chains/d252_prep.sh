#!/bin/bash
# D-252 preparation: v3.1's trunk features for the tract head (D-249's clips), every pulse feature stage (D-248's list)
# in cache/d252, and D-238's trunk and feature passes over the dev recordings. No head is trained here.
set -u
cd /c/github/voice-analyser
LOG=${D252_LOG:-runs/orchestrator.log}
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d252_v31_heads.py
RL=runs/d252
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d252_prep $*"; exit 1; }
export MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export D224_WORKERS=12 D225_WORKERS=12 D234_WORKERS=12 D235_WORKERS=12 D236_WORKERS=12 D243_WORKERS=12
unset D223_SMOKE_N D233_SMOKE_N D234_SMOKE_N D235_SMOKE_N D236_SMOKE_N D243_SMOKE_N D252_SMOKE_N
mkdir -p $RL
$PY scripts/power_mode.py balanced < /dev/null > /dev/null 2>&1; say "d252_prep: power mode -> balanced"
say "d252_prep: tract features (GPU) alongside the pulse stages"
$PY -u $S tract_features < /dev/null > $RL/tract_features.log 2>&1 &
TF=$!
$PY -u $S link < /dev/null > $RL/link.log 2>&1 || fail "link ($RL/link.log)"
for s in trunk_h inputs f0_stat pds prep feats_stat f0_moving feats_moving truth; do
  say "d252_prep: stage $s"
  $PY -u $S stage $s < /dev/null > $RL/stage_$s.log 2>&1 || fail "stage $s ($RL/stage_$s.log)"
done
say "d252_prep: real-voice trunk pass"
$PY -u $S real_trunk < /dev/null > $RL/real_trunk.log 2>&1 || fail "real_trunk ($RL/real_trunk.log)"
say "d252_prep: real-voice feature passes"
OMP_NUM_THREADS=4 $PY -u $S real_feats < /dev/null > $RL/real_feats.log 2>&1 || fail "real_feats ($RL/real_feats.log)"
wait $TF || fail "tract_features ($RL/tract_features.log)"
say "d252_prep: done"
