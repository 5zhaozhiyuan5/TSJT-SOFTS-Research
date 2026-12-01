#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PRETRAINED_WEIGHTS_PATH="\${PRETRAINED_WEIGHTS_PATH:-/home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth}"
DATA="\${DATA:-CAD5_few_shot}"
SEED="\${SEED:-6666}"
DEVICE="\${DEVICE:-cuda:0}"
BATCH_SIZE="\${BATCH_SIZE:-16}"
EPOCHS="\${EPOCHS:-500}"
PATIENCE="\${PATIENCE:-100}"

if [[ ! -f "$PRETRAINED_WEIGHTS_PATH" ]]; then
  echo "[ERROR] pretrained checkpoint not found: $PRETRAINED_WEIGHTS_PATH" >&2
  echo "Set PRETRAINED_WEIGHTS_PATH=/absolute/path/to/best_model.pth and rerun." >&2
  exit 2
fi

COMMON_ARGS=(
  --data "$DATA"
  --seed "$SEED"
  --device "$DEVICE"
  --batch_size "$BATCH_SIZE"
  --epochs "$EPOCHS"
  --es_patience "$PATIENCE"
  --pretrained_weights_path "$PRETRAINED_WEIGHTS_PATH"
  --bank_exclusion_steps 12
  --ramp_rank 4
  --ramp_topk 4
  --ramp_temperature 0.2
)

python train_ramp.py --experiment A \
  --save_dir "./logs/RAMP_A_\${DATA}_seed\${SEED}" \
  "\${COMMON_ARGS[@]}"

python train_ramp.py --experiment B \
  --save_dir "./logs/RAMP_B_\${DATA}_seed\${SEED}" \
  "\${COMMON_ARGS[@]}"

python train_ramp.py --experiment C \
  --save_dir "./logs/RAMP_C_\${DATA}_seed\${SEED}" \
  "\${COMMON_ARGS[@]}"

echo "[DONE] RAMP A/B/C runs finished."
