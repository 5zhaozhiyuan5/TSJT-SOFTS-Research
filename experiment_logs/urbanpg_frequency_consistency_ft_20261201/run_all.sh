#!/usr/bin/env bash
set -euo pipefail
RUN_ROOT=/home/zhaozhiyuan/urbanpg_frequency_consistency_ft_20261201
SOURCE="$RUN_ROOT/UrbanPG_few_shot_github"
PYTHON=/home/zhaozhiyuan/urbanpg_env/bin/python
PRETRAINED=/home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth
DATA=CAD5_few_shot
SEED=6666
BATCH=16
EPOCHS=500
PATIENCE=100
cd "$SOURCE"
exec >> "$RUN_ROOT/runner.log" 2>&1
run_one() {
  variant="$1"
  shift
  out="$RUN_ROOT/outputs/$DATA/seed$SEED/$variant"
  mkdir -p "$out"
  if [ -s "$out/summary.json" ]; then
    echo "[SKIP_COMPLETE] $variant $(date -Is)"
    return 0
  fi
  echo "[START] $variant $(date -Is)"
  if "$PYTHON" -u train_fine_personalized.py \
    --data "$DATA" --pretrained_weights_path "$PRETRAINED" \
    --device cuda:0 --seed "$SEED" --batch_size "$BATCH" \
    --epochs "$EPOCHS" --es_patience "$PATIENCE" --save_dir "$out" \
    "$@" > "$out/console.log" 2>&1; then
    echo "[COMPLETE] $variant $(date -Is)"
  else
    rc=$?
    echo "[FAILED] $variant exit=$rc $(date -Is)"
    return "$rc"
  fi
}
run_one control --no_freq_prompt --no_consistency
run_one frequency_only --no_consistency
run_one consistency_only --no_freq_prompt
run_one full
printf 'ALL_ABLATIONS_COMPLETE=%s\n' "$(date -Is)"
