#!/usr/bin/env bash
set -euo pipefail

# Run from UrbanPG_few_shot_github. Set SRC to an existing pretrained backbone.
: "${SRC:?Set SRC=/absolute/path/to/source_pretrain_best_model.pth}"
test -f "$SRC" || { echo "Pretrained checkpoint not found: $SRC" >&2; exit 1; }
DEVICE="${DEVICE:-cuda:0}"
# Upstream ReAugment resolver recognizes exact "cuda" (not "cuda:0").
GEN_DEVICE="cuda"
DATA="${DATA:-CAD5_few_shot}"
SEED="${SEED:-6666}"
ROOT="experiments/reaugment_promptgain_20261130/outputs/${DATA}/seed${SEED}"
# Default to NEW experiments only; E0 and E1 are available as D1 historical controls.
# Set ARMS="E0 E1 E2 E3 E4" to rerun every arm with identical logging.
ARMS="${ARMS:-E2 E3 E4}"

mkdir -p "$ROOT"

# Keep all four enhanced arms identical except reward and final sampling temperature.
gen() {
  local arm="$1" mode="$2" weight="$3" temperature="$4"
  mkdir -p "$ROOT/$arm"
  python -u reaugment_urbanpg.py \
    --data "./data/$DATA" --out "$ROOT/$arm/synthetic.pt" \
    --pretrained_weights_path "$SRC" \
    --device "$GEN_DEVICE" --seed "$SEED" \
    --work_dir "$ROOT/$arm/generator" \
    --model_zoo_size 3 --zoo_epochs 5 --zoo_batch_size 16 \
    --vmae_epochs 10 --vmae_batch_size 16 \
    --grpo_epochs 5 --grpo_group_size 4 \
    --augmentation_multiplier 2.0 --holdout_fraction 0.2 \
    --reward_mode "$mode" --gain_weight "$weight" \
    --generation_temperature "$temperature" \
    --reward_log_path "$ROOT/$arm/rewards.jsonl" \
    2>&1 | tee "$ROOT/$arm/generate.log"
  python experiments/reaugment_d0/audit_synthetic.py \
    --data "$DATA" --synthetic "$ROOT/$arm/synthetic.pt" \
    --output "$ROOT/$arm/audit.json"
}

finetune() {
  local arm="$1"
  mkdir -p "$ROOT/$arm"
  local extra=()
  if [[ "$arm" != "E0" ]]; then
    extra=(--augmented_pt "$ROOT/$arm/synthetic.pt" --synthetic_ratio 0.25 --aug_weight 0.25)
  fi
  python -u train_fine.py \
    --data "$DATA" --device "$DEVICE" --seed "$SEED" \
    --batch_size 16 --steps_per_epoch 32 --epochs 500 \
    --es_patience 100 --workers 0 \
    --pretrained_weights_path "$SRC" \
    --save "$ROOT/$arm/finetune/" "${extra[@]}" \
    2>&1 | tee "$ROOT/$arm/finetune.log"
}

for arm in $ARMS; do
  case "$arm" in
    E0) finetune E0 ;;
    E1) gen E1 zoo 0.0 1.0; finetune E1 ;;
    E2) gen E2 virtual 0.2 1.0; finetune E2 ;;
    E3) gen E3 grad 0.2 1.0; finetune E3 ;;
    E4) gen E4 grad 0.2 0.5; finetune E4 ;;
    *) echo "Unknown arm: $arm" >&2; exit 2 ;;
  esac
done
