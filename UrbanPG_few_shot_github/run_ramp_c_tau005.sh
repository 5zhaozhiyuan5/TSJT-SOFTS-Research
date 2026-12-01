#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PRETRAINED_WEIGHTS_PATH="${PRETRAINED_WEIGHTS_PATH:-/home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth}"

python train_ramp.py \
  --experiment C \
  --save_dir "./logs/RAMP_C_tau005_CAD5_few_shot_seed6666" \
  --data CAD5_few_shot \
  --seed 6666 \
  --device cuda:0 \
  --batch_size 16 \
  --epochs 500 \
  --es_patience 100 \
  --pretrained_weights_path "$PRETRAINED_WEIGHTS_PATH" \
  --bank_exclusion_steps 12 \
  --ramp_rank 4 \
  --ramp_topk 4 \
  --ramp_temperature 0.05
