#!/usr/bin/env bash
# D-211 scoring (registered 2026-12-08). For each arm once both its seeds are trained (B: while B+I trains, GPU in
# parallel as Hannah allows): closed-phase frames and windowed paired measures against 5b's seeds, the length measures
# (vtl_score_joint.py), D-050's probe suite, D-203's clips through each trunk and the held-out validation
# (d211_score.py features / val), D-160's measures (CPU). Then the decision and report (d211_score.py report).
# Every step skips if its output exists.
# Arg: windowed scratch dir holding ptdb_egg_sub.npz and m2cache_sub [cache/m3w].
set -u
SW="${1:-cache/m3w}"
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d211 score $*; stopping"; exit 1; }
export MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda
PY=./.venv/Scripts/python.exe
SA=scripts/analysis
A=reports/analysis
F=$A/paired/w400
O=$A/d211
mkdir -p $F $O
B1=d040_5b_s1_b20k; B2=d040_5b_s2_b20k

closed() {  # name
  grep -q "\"$1\"\|'$1'" <($PY -c "import numpy as np; print(list(np.load('$SW/ptdb_egg_sub.npz').files))") \
    || $PY -u $SA/add_model.py "$SW" $1 runs/$1/ckpt_last.pt _sub > "$SW/add_sub_$1.log" 2>&1 || fail "closed phase $1"
}
paired() {  # ref, run
  [ -s $F/$1_vs_$2.txt ] || VA_TIERS=dev $PY -I $SA/m2_paired_sub.py "$SW/m2cache_sub" $1=runs/$1/ckpt_last.pt $2=runs/$2/ckpt_last.pt \
    > $F/$1_vs_$2.txt 2>&1 || fail "paired $2"
}
probes() {  # run
  local ck=runs/$1/ckpt_last.pt L=runs/d211_probes_$1.log
  for p in counterfactual bandwidth polezero chain articulation shift timing voice stretch bwhold gain valley; do
    [ -s reports/probes/$p/$1.json ] || $PY -m vocal_analysis.eval.probes.run score $p $ck >> $L 2>&1 || fail "probe $p $1"
  done
  [ -s reports/probes/channel/$1.json ] || $PY -m vocal_analysis.eval.probes.channel score $ck >> $L 2>&1 || fail "probe channel $1"
  [ -s reports/probes/scale/$1.json ] || $PY -m vocal_analysis.eval.probes.scale score $ck >> $L 2>&1 || fail "probe scale $1"
  [ -s reports/probes/reversal/$1.json ] || $PY -m vocal_analysis.eval.probes.reversal $ck >> $L 2>&1 || fail "probe reversal $1"
  [ -s reports/probes/bw_evidence/$1.json ] || $PY -m vocal_analysis.eval.probes.bw_evidence $ck >> $L 2>&1 || fail "probe bw_evidence $1"
}
arm() {  # tag (b | bi), json name (B | BpI)
  local C1=d211_$1_s1_b20k C2=d211_$1_s2_b20k
  say "d211 score: arm $1"
  ( VA_DEVICE=cpu $PY $SA/d160_score.py run $C1,$C2 > runs/d211_d160_$1.log 2>&1 && echo "exit 0" >> runs/d211_d160_$1.log \
    || echo "exit 1" >> runs/d211_d160_$1.log ) &
  closed $C1; closed $C2
  paired $B1 $C1
  paired $B2 $C2
  [ -s $O/vtl_joint_$2.json ] || VA_SEED_MEANS="$2=$C1+$C2;5b=$B1+$B2" VA_SEED_PAIRS="pair=$C1+$C2:$B1+$B2;s1=$C1:$B1;s2=$C2:$B2" \
    $PY -u $SA/vtl_score_joint.py $O/vtl_joint_$2.txt $B1=runs/$B1/ckpt_last.pt $B2=runs/$B2/ckpt_last.pt \
    $C1=runs/$C1/ckpt_last.pt $C2=runs/$C2/ckpt_last.pt > $O/vtl_joint_$2.out 2>&1 || fail "vtl scoring $1"
  $PY -u $SA/d211_score.py features $C1,$C2 >> runs/d211_features.log 2>&1 || fail "features $1"
  probes $C1
  probes $C2
  say "d211 score: arm $1 GPU done"
}
wait_ckpt() {  # run
  until [ -f runs/$1/ckpt_last.pt ] && grep -q '"step": 20000' runs/$1/log.jsonl 2>/dev/null; do
    tail -n +$((START + 1)) $LOG | grep -q "FAILED: d211 [^s]" && { say "d211 score: training chain failed; not scoring"; exit 1; }
    sleep 300
  done
}

START=$(wc -l < $LOG)
wait_ckpt d211_b_s2_b20k
arm b B
wait_ckpt d211_bi_s2_b20k
arm bi BpI
$PY -u $SA/d211_score.py val $B1,$B2,d211_b_s1_b20k,d211_b_s2_b20k,d211_bi_s1_b20k,d211_bi_s2_b20k >> runs/d211_val.log 2>&1 \
  || fail "val"
for t in b bi; do
  until grep -q "^exit" runs/d211_d160_$t.log 2>/dev/null; do sleep 120; done
  grep -q "^exit 0" runs/d211_d160_$t.log || fail "D-160 measures $t (runs/d211_d160_$t.log)"
done
$PY -X utf8 $SA/d211_score.py report "$SW" > runs/d211_report.log 2>&1 || fail "report"
say "d211: $(grep '^DECISION' $O/d211.txt)"
say "d211 score: done; GPU free"
