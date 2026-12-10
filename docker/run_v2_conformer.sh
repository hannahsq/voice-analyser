#!/bin/bash
# A rented-GPU test run on synthetic data only: render train_v2 inside the container, train the synthetic-only
# Conformer (conformer_v2_s{0,1,2}'s recipe: 16k steps WSD, then a 4k decay branch from step 16000), and leave the
# checkpoints and logs under $VA_WORK/runs for copying out. Judged against the local seeds (docs/models.md), to
# 3 significant figures (D-164 amendment 3).
#   run_v2_conformer.sh SEED [N_CLIPS] [STEPS]    (N_CLIPS and STEPS only shrink it for smoke tests)
set -euo pipefail
SEED=${1:?seed}
N=${2:-100000}
STEPS=${3:-16000}
W=${VA_WORK:-/work}
DATA=$W/data/synth/train_v2
RUN=$W/runs/conformer_v2_s${SEED}_rented
cd /app
# The loader's workers pass batches through /dev/shm; Docker's default (64 MB) fails at the first batch.
SHM_KB=$(df -k --output=size /dev/shm | tail -1)
if [ "$SHM_KB" -lt 1048576 ]; then
  echo "/dev/shm is $(( SHM_KB / 1024 )) MB: run the container with --shm-size=8g (or --ipc=host)" >&2
  exit 1
fi
if [ ! -f "$DATA/index.json" ]; then
  va synth train --n "$N" --seed 2 --workers "$(nproc)" --out "$DATA"
fi
python docker/check_synth_config.py "$DATA/index.json" docker/train_v2_synth_config.json
MODEL=()
for kv in temporal=conformer conformer_dim=128 conformer_layers=2 conformer_heads=4 conformer_kernel=15 conformer_ff_mult=2; do
  MODEL+=(--model-set "$kv")  # one KEY=VALUE per flag
done
if [ ! -f "$RUN/ckpt_$(printf %06d "$STEPS").pt" ]; then
  va train teacher --data "$DATA" --out "$RUN" --steps "$STEPS" --workers "$(( $(nproc) > 12 ? 12 : $(nproc) ))" \
    --train-set seed="$SEED" "${MODEL[@]}"
fi
va train teacher --branch-from "$RUN/ckpt_$(printf %06d "$STEPS").pt" --decay-steps $(( STEPS / 4 ))
echo "done: $RUN and its decay branch"
