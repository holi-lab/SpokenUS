#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/load_env.sh
: "${SPOKENUS_STAGE1_DIR:?set SPOKENUS_STAGE1_DIR (see .env.example)}"
: "${SPOKENUS_DATA_DIR:?set SPOKENUS_DATA_DIR (see .env.example)}"

num_gpus=${NUM_GPUS:-5}
num_workers=32
prefetch=200
model_dir=${MODEL_DIR:-exp/stage2}
tensorboard_dir=${TENSORBOARD_DIR:-tensorboard/stage2}

extra_args=()
if [ -n "${CHECKPOINT:-}" ]; then
    extra_args+=(--checkpoint "$CHECKPOINT")
fi
if [ -n "${WANDB_RUN_NAME:-}" ]; then
    extra_args+=(--use_wandb --wandb_run_name "$WANDB_RUN_NAME")
fi

mkdir -p "$model_dir" "$tensorboard_dir"

torchrun --nnodes=1 --nproc_per_node="$num_gpus" \
    -m spokenus.train.run \
    --config configs/stage2.yaml \
    --train_data "$SPOKENUS_DATA_DIR/train.data.list" \
    --cv_data "$SPOKENUS_DATA_DIR/valid.data.list" \
    --model_dir "$model_dir" \
    --tensorboard_dir "$tensorboard_dir" \
    --ddp.dist_backend nccl \
    --num_workers "$num_workers" \
    --prefetch "$prefetch" \
    --pin_memory \
    --use_amp \
    "${extra_args[@]}"
