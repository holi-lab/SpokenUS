#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/load_env.sh
: "${SPOKENUS_STAGE1_DATA_DIR:?set SPOKENUS_STAGE1_DATA_DIR to the folder with train_chat.jsonl and valid_chat.jsonl (see .env.example)}"

config=${1:-stage1/sft.yaml}
num_gpus=${2:-4}
master_port=${3:-29500}

if [ ! -f "$config" ]; then
    echo "Config file not found: $config" >&2
    exit 1
fi

torchrun --nproc_per_node="$num_gpus" --master_port="$master_port" \
    stage1/run_finetune.py --config "$config"
