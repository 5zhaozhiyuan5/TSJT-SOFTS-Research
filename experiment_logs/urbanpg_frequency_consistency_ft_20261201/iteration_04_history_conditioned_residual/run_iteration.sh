#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/zhaozhiyuan/urbanpg_frequency_consistency_ft_20261201/iteration_04_history_conditioned_residual
CODE="$ROOT/code/UrbanPG_few_shot_github"
PY=/home/zhaozhiyuan/urbanpg_env/bin/python
CHECKPOINT=/home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth

run_variant() {
  local variant="$1"
  shift
  local save_dir="$ROOT/outputs/CAD5_few_shot/seed6666/$variant"
  mkdir -p "$save_dir"
  cd "$CODE"
  printf '[START] %s %s\n' "$variant" "$(date -Is)" | tee -a "$ROOT/runner.log"
  "$PY" -u train_fine_personalized.py \
    --data CAD5_few_shot \
    --device cuda:0 \
    --input_dim 3 \
    --channels 256 \
    --num_nodes 211 \
    --input_len 12 \
    --output_len 12 \
    --batch_size 16 \
    --learning_rate 0.001 \
    --weight_decay 0.0001 \
    --epochs 500 \
    --es_patience 100 \
    --grad_clip 5.0 \
    --seed 6666 \
    --pretrained_weights_path "$CHECKPOINT" \
    --save_dir "$save_dir" \
    --use_history_adapter \
    --history_adapter_hidden_dim 32 \
    --history_adapter_l2 0.1 \
    --history_adapter_horizon_smoothness 0.1 \
    "$@" 2>&1 | tee "$save_dir/console.log"
  printf '[COMPLETE] %s %s\n' "$variant" "$(date -Is)" | tee -a "$ROOT/runner.log"
}

run_variant history_adapter_only --no_freq_prompt --no_consistency
run_variant frequency_history_adapter --no_consistency
