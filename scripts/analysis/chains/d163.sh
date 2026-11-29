#!/usr/bin/env bash
# D-163 (registered 2026-11-29), part 1: M3's acceptance needs a second teacher v2 seed. First a replica check (a decay
# branch from teacher_v2/ckpt_016000.pt with today's trainer against teacher_v2_d16k); if it reproduces, teacher_v2s1
# continues from step 6000 on the v2 recipe (constant to 16000, then the 4000-step decay) as teacher_v2s1_d16k, and gets
# every probe. teacher_v2_d16k gets the probes it lacks (the valley probe). The scoring is part 2, its own chain.
# Every step skips if its output exists.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d163 $*; stopping"; exit 1; }
export MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda
PY=./.venv/Scripts/python.exe
VA=./.venv/Scripts/va.exe
SA=scripts/analysis

branch() {  # out, parent checkpoint, decay steps, final step, [extra]
  local r=$1 ck=$2 dec=$3 last=$4
  if [ ! -f runs/$r/ckpt_last.pt ] || ! grep -q "\"step\": $last" runs/$r/log.jsonl; then
    say "d163: training $r"
    mkdir -p runs/$r
    $VA train teacher --branch-from $ck --decay-steps $dec --workers 12 --out runs/$r ${5:-} >> runs/$r/train.log 2>&1 \
      || fail "train $r"
  fi
}
probes() {  # run
  local ck=runs/$1/ckpt_last.pt L=runs/d163_probes_$1.log
  for p in counterfactual bandwidth polezero chain articulation shift timing voice stretch bwhold gain valley; do
    [ -s reports/probes/$p/$1.json ] || $PY -m vocal_analysis.eval.probes.run score $p $ck >> $L 2>&1 || fail "probe $p $1"
  done
  [ -s reports/probes/channel/$1.json ] || $PY -m vocal_analysis.eval.probes.channel score $ck >> $L 2>&1 || fail "probe channel $1"
  [ -s reports/probes/scale/$1.json ] || $PY -m vocal_analysis.eval.probes.scale score $ck >> $L 2>&1 || fail "probe scale $1"
  [ -s reports/probes/reversal/$1.json ] || $PY -m vocal_analysis.eval.probes.reversal $ck >> $L 2>&1 || fail "probe reversal $1"
  [ -s reports/probes/bw_evidence/$1.json ] || $PY -m vocal_analysis.eval.probes.bw_evidence $ck >> $L 2>&1 || fail "probe bw_evidence $1"
}

say "d163: start (replica check)"
branch d163_v2_replica runs/teacher_v2/ckpt_016000.pt 4000 20000
$PY $SA/d163_replica.py > runs/d163_replica.log 2>&1
rc=$?
if [ $rc -eq 0 ]; then
  say "d163: replica reproduces; training the second v2 seed"
  branch teacher_v2s1_d16k runs/teacher_v2s1/ckpt_006000.pt 14000 20000 "--train-set decay_hold=10000"
  probes teacher_v2s1_d16k
elif [ $rc -eq 3 ]; then
  say "d163: replica does NOT reproduce (reports/analysis/d163/replica.txt); no second seed, D-163's single-seed fallback"
else
  fail "replica check script (runs/d163_replica.log)"
fi
probes teacher_v2_d16k
say "d163: part 1 done"
