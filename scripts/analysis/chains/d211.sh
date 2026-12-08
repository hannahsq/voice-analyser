#!/usr/bin/env bash
# D-211 (registered 2026-12-08): teacher v3.2's training. Renders train_v3b (B) and trains B seeds 1 and 2 from scratch
# on 5b's recipe (chains/d040.sh: rA + joint VTL head, 16,000 constant steps, then the 4,000-step decay branch), with
# the set in train_v2's place (synth_extra_replace) and its acoustic labels (extra_acoustic_labels; equal to the closed
# ones in B). train_v3bi (B+I) renders on the CPU during B's training, then trains the same way. Scoring is its own
# chain. Every step skips if its output exists.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d211 $*; stopping"; exit 1; }
export MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda
PY=./.venv/Scripts/python.exe
VA=./.venv/Scripts/va.exe
SA=scripts/analysis
RV="--resynth-val data/resynth/vocalset_val_d16k --resynth-val data/resynth/zeroth_korean_val_d16k"
R2="--resynth data/resynth/vocalset_train_d16k --resynth data/resynth/zeroth_korean_train_d16k"
V="--train-set vtl=new --train-set vtl_start=0 --train-set vtl_schedule=model --train-set vtl_detach=1000 --train-set vtl_warmup=300
   --train-set vtl_gate_ramp=700 --train-set vtl_optimizer=adamw --train-set vtl_lr=0.001 --train-set vtl_weight_decay=0.01 --train-set vtl_seed=0"
mkdir -p reports/analysis/d211
git -C ../voice-analyser-synth log -1 --format="%H %s" > reports/analysis/d211/synth_commit.txt

render() {  # arm, dir, workers
  if [ ! -f $2/flat/done ]; then
    say "d211: rendering $2"
    $PY -u $SA/d211_make_sets.py render $1 $2 $3 >> runs/d211_render_$1.log 2>&1 || fail "render $2"
    $PY -c "from vocal_analysis.train.data import consolidate; consolidate('$2')" >> runs/d211_render_$1.log 2>&1 \
      || fail "consolidate $2"
    say "d211: $2 rendered"
  fi
  # 5b's joint VTL head trains on the per-frame length labels, which vtl_labels.py writes beside flat/ (the first
  # start, 2026-12-08, lacked them: every clip's target was NaN and the VTL loss 0). Checked against rendered D-211
  # clips of both arms, source guard and conversion included (lengths, tube flag and frame counts agree).
  if [ ! -f $2/flat/label_length_cm.npy ]; then
    $PY -u $SA/vtl_labels.py $2 8 >> runs/d211_render_$1.log 2>&1 || fail "VTL labels $2"
    say "d211: $2's VTL labels written"
  fi
  # C: is short of space (2026-12-08, Hannah: archive to the NAS): once packed, training reads only flat/, so the shards
  # go to the NAS cold cache (scripts/cold_store.sh: tested archive, then deleted locally). Restore: 7z x the archive
  # into the repo root, then move <set>/shards_cold/shard_*.npz back into <set>/.
  if ls $2/shard_*.npz > /dev/null 2>&1; then
    mkdir -p $2/shards_cold && mv $2/shard_*.npz $2/shards_cold/ || fail "moving $2's shards"
  fi
  if [ -d $2/shards_cold ]; then
    say "d211: archiving $2's shards to the NAS"
    bash scripts/cold_store.sh $2/shards_cold >> runs/d211_cold.log 2>&1
    [ -d $2/shards_cold ] && fail "archiving $2's shards (runs/d211_cold.log)"
    say "d211: $2's shards archived"
  fi
}

run() {  # name, seed, set
  local R=runs/d211_$1 B=runs/d211_$1_b20k
  mkdir -p $R $B
  [ -f $3/flat/label_length_cm.npy ] || fail "no VTL labels in $3"
  if [ ! -f $R/ckpt_016000.pt ]; then
    say "d211: $R (5b's recipe, seed $2, $3)"
    $VA train teacher --data data/synth/train_v2 $R2 $RV --steps 16000 --out $R --model-set temporal=conformer --workers 8 \
      --optimizer muon_adan --train-set lr=0.002 --train-set rest_lr_scale=5 --train-set weight_decay=0.007 --train-set warmup=1000 \
      --train-set crop_frames=32,400 --train-set seed=$2 $V \
      --train-set synth_extra=$3 --train-set synth_extra_replace=true --train-set extra_acoustic_labels=true \
      >> $R/train.log 2>&1 || fail "$R"
    [ -f $R/ckpt_016000.pt ] || fail "no step-16000 checkpoint in $R"
  fi
  if [ ! -f $B/ckpt_last.pt ]; then
    say "d211: $B (decay 4000 from 16000)"
    $VA train teacher --branch-from $R/ckpt_016000.pt --decay-steps 4000 --workers 8 --out $B >> $B/train.log 2>&1 || fail "$B"
  fi
}

say "d211: start"
render b data/synth/train_v3b 24
render bi data/synth/train_v3bi 16 &   # CPU, overlapping B's training
RB=$!
run b_s1 1 data/synth/train_v3b
run b_s2 2 data/synth/train_v3b
wait $RB || fail "render train_v3bi"
[ -f data/synth/train_v3bi/flat/done ] || fail "train_v3bi not consolidated"
run bi_s1 1 data/synth/train_v3bi
run bi_s2 2 data/synth/train_v3bi
say "d211: training done"
say "d211: GPU free"
