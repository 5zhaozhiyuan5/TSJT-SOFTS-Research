#!/usr/bin/env bash
set -euo pipefail
# Run from UrbanPG_few_shot_github/ after the previous E1/E2 generators have finished.
: "${SRC:?Set SRC to the exact seed6666 source pretrain checkpoint}"
test -f "$SRC"
CITY="${CITY:-CAD5_few_shot}"
SEED="${SEED:-6666}"
OLDROOT="${OLDROOT:-experiments/reaugment_promptgain_20261130/outputs/$CITY/seed$SEED}"
ROOT="${ROOT:-experiments/reaugment_repair_20261130/outputs/$CITY/seed$SEED}"
ARMS="${ARMS:-F1 F2}"
DEVICE="${DEVICE:-cuda:0}"
mkdir -p "$ROOT"

for arm in $ARMS; do
  case "$arm" in
    F1) old=E1 ;;
    F2) old=E2 ;;
    *) echo "Unknown arm $arm" >&2; exit 2 ;;
  esac
  input="$OLDROOT/$old/synthetic.pt"
  test -f "$input" || { echo "Missing original artifact: $input" >&2; exit 3; }
  mkdir -p "$ROOT/$arm"
  python -u experiments/reaugment_repair_20261130/repair_artifact.py \
    --input "$input" --out "$ROOT/$arm/synthetic.pt" --data "$CITY" \
    2>&1 | tee "$ROOT/$arm/repair.log"
  python -u experiments/reaugment_d0/audit_synthetic.py \
    --data "$CITY" --synthetic "$ROOT/$arm/synthetic.pt" \
    --output "$ROOT/$arm/audit.json" \
    2>&1 | tee "$ROOT/$arm/audit.log"
  python -u train_fine.py --data "$CITY" --device "$DEVICE" --seed "$SEED" \
    --batch_size 16 --steps_per_epoch 32 --epochs 500 --es_patience 100 --workers 0 \
    --pretrained_weights_path "$SRC" \
    --augmented_pt "$ROOT/$arm/synthetic.pt" --synthetic_ratio 0.25 --aug_weight 0.25 \
    --save "$ROOT/$arm/finetune/" \
    2>&1 | tee "$ROOT/$arm/finetune.log"
done
python experiments/reaugment_repair_20261130/collect_repair.py --root "$ROOT" --oldroot "$OLDROOT"
