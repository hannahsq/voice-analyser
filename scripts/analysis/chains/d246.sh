#!/bin/bash
# D-246: E1's real-voice round trip (dry run) on Saarbrücken healthy dev vowels. CPU only. Waits for D-247 (whose choice
# of pulse arm it uses), then scores and reports. Skips recordings already scored.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
PY=./.venv/Scripts/python.exe
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { $PY scripts/power_mode.py efficiency < /dev/null > /dev/null 2>&1; say "FAILED: d246 $*"; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset D246_CACHE D246_REP D246_SMOKE_N
S=scripts/analysis/d246_real_round_trip.py
mkdir -p runs/d246
say "d246: queued, waiting for d247"
until grep -q "d247: done\|FAILED: d247" "$LOG"; do sleep 60; done
grep -q "FAILED: d247" "$LOG" && say "d246: note - d247 failed; scoring with W1L"
$PY scripts/power_mode.py balanced < /dev/null >> runs/d246/power.log 2>&1; say "d246: power mode -> balanced ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
for step in score report; do
  say "d246: $step"
  $PY -u $S $step < /dev/null > runs/d246/$step.log 2>&1 || fail "$step (runs/d246/$step.log)"
done
$PY scripts/power_mode.py efficiency < /dev/null >> runs/d246/power.log 2>&1; say "d246: power mode -> efficiency ($($PY scripts/power_mode.py < /dev/null 2>&1 | tail -1))"
say "d246: done"
