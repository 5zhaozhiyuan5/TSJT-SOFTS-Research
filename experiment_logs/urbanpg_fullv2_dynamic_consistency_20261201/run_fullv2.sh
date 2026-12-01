#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/zhaozhiyuan/urbanpg_fullv2_dynamic_consistency_20261201"
CODE_DIR="$ROOT/code/UrbanPG_few_shot_github"
PYTHON="/home/zhaozhiyuan/urbanpg_env/bin/python"
DATA="/home/zhaozhiyuan/urbanpg_fewshot_20261129/code/data/CAD5_few_shot"
SOURCE_CHECKPOINT="/home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth"
TARGET_CHECKPOINT="/home/zhaozhiyuan/urbanpg_frequency_consistency_ft_20261201/iteration_06_regression_lora/outputs/CAD5_few_shot/seed6666/frequency_consistency_control/best_model.pth"
DIAG_DIR="$ROOT/diagnostics/CAD5_few_shot/seed6666"
OUT="$ROOT/outputs/CAD5_few_shot/seed6666/fullv2_dynamic_consistency"

mkdir -p "$DIAG_DIR" "$OUT"
cd "$CODE_DIR"

echo "[DIAGNOSTICS_START] $(date -Is)" | tee -a "$ROOT/runner.log"
if [[ -s "$DIAG_DIR/fullv2_diagnostic.json" ]]; then
  echo "[DIAGNOSTICS_REUSED] existing train-only report: $DIAG_DIR/fullv2_diagnostic.json" \
    | tee -a "$ROOT/runner.log"
else
  "$PYTHON" -u diagnose_fullv2.py \
    --data "$DATA" \
    --input_len 12 \
    --output_len 12 \
    --batch_size 16 \
    --device cuda:0 \
    --seed 6666 \
    --pretrained_weights_path "$SOURCE_CHECKPOINT" \
    --target_checkpoint "$TARGET_CHECKPOINT" \
    --output_dir "$DIAG_DIR" 2>&1 | tee "$DIAG_DIR/diagnose_console.log"
fi
echo "[DIAGNOSTICS_COMPLETE] $(date -Is)" | tee -a "$ROOT/runner.log"

existing_summary="$(find "$ROOT/outputs/CAD5_few_shot/seed6666" \
  -maxdepth 2 -type f \
  -path '*/fullv2_dynamic_consistency*/summary.json' -print -quit)"
if [[ -n "$existing_summary" ]]; then
  echo "[TRAIN_ALREADY_COMPLETE] refusing to rerun $existing_summary" \
    | tee -a "$ROOT/runner.log"
  exit 0
fi

echo "[TRAIN_START] fullv2_dynamic_consistency $(date -Is)" | tee -a "$ROOT/runner.log"
"$PYTHON" -u train_fine_personalized.py \
  --data "$DATA" \
  --input_dim 3 \
  --channels 256 \
  --num_nodes 211 \
  --input_len 12 \
  --output_len 12 \
  --batch_size 16 \
  --seed 6666 \
  --pretrained_weights_path "$SOURCE_CHECKPOINT" \
  --save_dir "$OUT" \
  --consistency_representation dynamic_prompt \
  --similarity_threshold_file "$DIAG_DIR/fullv2_diagnostic.json" \
  --independent_rng_streams 2>&1 | tee "$OUT/console.log"
echo "[TRAIN_COMPLETE] fullv2_dynamic_consistency $(date -Is)" | tee -a "$ROOT/runner.log"
