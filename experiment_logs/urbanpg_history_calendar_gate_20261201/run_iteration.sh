#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/zhaozhiyuan/urbanpg_history_calendar_gate_20261201"
CODE_DIR="$ROOT/code/UrbanPG_few_shot_github"
PYTHON="/home/zhaozhiyuan/urbanpg_env/bin/python"
DATA="/home/zhaozhiyuan/urbanpg_fewshot_20261129/code/data/CAD5_few_shot"
CHECKPOINT="/home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth"
OUT="$ROOT/outputs/CAD5_few_shot/seed6666/history_calendar_gate"

if [ -e "$OUT" ]; then
  echo "[ABORT] Output path already exists; refusing to repeat or overwrite: $OUT" >&2
  exit 2
fi
mkdir -p "$(dirname "$OUT")"
cd "$CODE_DIR"

echo "[START] history_calendar_gate $(date -Is)" | tee -a "$ROOT/runner.log"
"$PYTHON" -u train_fine_personalized.py \
  --data "$DATA" \
  --pretrained_weights_path "$CHECKPOINT" \
  --device cuda:0 \
  --input_dim 3 --channels 256 --num_nodes 211 \
  --input_len 12 --output_len 12 \
  --batch_size 16 --learning_rate 0.001 --weight_decay 0.0001 \
  --epochs 500 --es_patience 100 --seed 6666 \
  --use_history_adapter --history_adapter_dynamic_gate \
  --history_adapter_calendar_gate --no_consistency \
  --save_dir "$OUT" 2>&1 | tee "$ROOT/history_calendar_gate_console.log"
echo "[COMPLETE] history_calendar_gate $(date -Is)" | tee -a "$ROOT/runner.log"
