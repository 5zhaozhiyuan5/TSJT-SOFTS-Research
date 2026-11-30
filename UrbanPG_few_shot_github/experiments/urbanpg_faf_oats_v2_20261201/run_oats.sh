#!/usr/bin/env bash
set -eo pipefail
ROOT="$(pwd)"
cd "$ROOT"
if [ -z "$PRETRAINED" ]; then echo "Set PRETRAINED to the official source-pretrained UrbanPG checkpoint"; exit 1; fi
if [ -z "$DEVICE" ]; then DEVICE=cuda:0; fi
if [ -z "$DATA" ]; then DATA=CAD5_few_shot; fi
if [ -z "$SEED" ]; then SEED=6666; fi
for METHOD in baseline sel_only static_gen online explore_only; do
  echo "===== OATS v2: $METHOD ====="
  python -m experiments.urbanpg_faf_oats_v2_20261201.train_v2 --family oats --data "$DATA" --device "$DEVICE" --seed "$SEED" --pretrained_weights_path "$PRETRAINED" --epochs 500 --steps_per_epoch 32 --batch_size 16 --patience 100 --reference_windows 32 --oats_candidate_size 32 --oats_selected_size 16 --epsilon 0.5 --cache_beta 0.01 --clusters 4 --snr_threshold_db 3 --generator_epochs 100 --ddim_steps 10 --method "$METHOD"
done
