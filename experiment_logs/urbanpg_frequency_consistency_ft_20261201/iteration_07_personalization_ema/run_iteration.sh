#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/zhaozhiyuan/urbanpg_frequency_consistency_ft_20261201/iteration_07_personalization_ema"
CODE_DIR="$ROOT/code/UrbanPG_few_shot_github"
PYTHON="/home/zhaozhiyuan/urbanpg_env/bin/python"
DATA="/home/zhaozhiyuan/urbanpg_fewshot_20261129/code/data/CAD5_few_shot"
CHECKPOINT="/home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth"
OUT="$ROOT/outputs/CAD5_few_shot/seed6666"
mkdir -p "$OUT"
cd "$CODE_DIR"

run_one() {
  local name="$1"
  shift
  local save_dir="$OUT/$name"
  local console_log="$OUT/${name}_console.log"
  echo "[START] $name $(date -Is)" | tee -a "$ROOT/runner.log"
  "$PYTHON" -u train_fine_personalized.py \
    --data "$DATA" \
    --pretrained_weights_path "$CHECKPOINT" \
    --device cuda:0 \
    --input_dim 3 --channels 256 --num_nodes 211 \
    --input_len 12 --output_len 12 \
    --batch_size 16 --learning_rate 0.001 --weight_decay 0.0001 \
    --epochs 500 --es_patience 100 --seed 6666 \
    --save_dir "$save_dir" "$@" 2>&1 | tee "$console_log"
  echo "[COMPLETE] $name $(date -Is)" | tee -a "$ROOT/runner.log"
}

# The control is already complete and reproducible in iteration 06. Reuse it;
# do not spend another run on the same configuration.
run_one frequency_consistency_ema099 \
  --ema_personalization \
  --ema_decay 0.99
