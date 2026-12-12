#!/bin/bash
# D-236: moving f0. Renders (CPU pool); harmonic balance per frame (CPU pool, in the background) beside the trunks' pass
# (GPU) and the features (CPU pool); then the heads (retrained exactly, applied; CPU, in parallel) and the report.
# Every step skips what exists. Reads D-223 to D-235's caches.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d236 $*"; ./.venv/Scripts/python.exe scripts/power_mode.py efficiency < /dev/null > /dev/null; exit 1; }
export D236_WORKERS=16 D236_HB_WORKERS=12 D232_THREADS=5 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MIOPEN_FIND_MODE=FAST
unset D236_CACHE D236_REP D236_SMOKE_N D232_CACHE D232_EPOCHS
PY=./.venv/Scripts/python.exe
S=scripts/analysis/d236_moving_f0.py
O=cache/d236
mkdir -p runs/d236 $O
git -C ../voice-analyser-synth rev-parse HEAD > $O/synth_commit.txt
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
say "d236: render"
$PY -u $S render < /dev/null > runs/d236/render.log 2>&1 || fail "render (runs/d236/render.log)"
say "d236: hb (background)"
$PY -u $S hb < /dev/null > runs/d236/hb.log 2>&1 &
hbpid=$!
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d236: f0"
$PY -u $S f0 < /dev/null > runs/d236/f0.log 2>&1 || fail "f0 (runs/d236/f0.log)"
$PY scripts/power_mode.py balanced < /dev/null > /dev/null
say "d236: feats"
$PY -u $S feats < /dev/null > runs/d236/feats.log 2>&1 || fail "feats (runs/d236/feats.log)"
wait $hbpid || fail "hb (runs/d236/hb.log)"
say "d236: heads"
pids=()
for inp in H_bi1 H_bi2; do
  for arm in A ALL ALL2; do
    $PY -u $S heads $inp $arm < /dev/null > runs/d236/heads_${inp}_$arm.log 2>&1 &
    pids+=($!)
  done
done
for p in "${pids[@]}"; do wait $p || fail "heads (runs/d236/heads_*.log)"; done
say "d236: report"
$PY -u $S report < /dev/null > runs/d236/report.log 2>&1 || fail "report (runs/d236/report.log)"
mkdir -p reports/analysis/d236 && cp $O/synth_commit.txt reports/analysis/d236/
$PY scripts/power_mode.py efficiency < /dev/null > /dev/null
say "d236: done"
