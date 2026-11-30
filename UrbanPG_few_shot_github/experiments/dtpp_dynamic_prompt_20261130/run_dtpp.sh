#!/usr/bin/env bash
set -euo pipefail

# Run from UrbanPG_few_shot_github.
# Compares the original static-prompt UrbanPG against DTPP under identical
# real target TRAIN windows, update budgets, seeds and checkpoint selection.
: "${SRC:?Set SRC to the official source-domain UrbanPG checkpoint}"
test -f "$SRC" || { echo "[ERROR] missing source checkpoint: $SRC" >&2; exit 2; }

DEVICE="${DEVICE:-cuda:0}"
DATASET="${DATASET:-CAD5_few_shot}"
SEEDS="${SEEDS:-6666 2026}"
OUT="${OUT:-experiments/dtpp_dynamic_prompt_20261130/logs}"
BATCH_SIZE="${BATCH_SIZE:-16}"
STEPS_PER_EPOCH="${STEPS_PER_EPOCH:-32}"
EPOCHS="${EPOCHS:-500}"
PATIENCE="${PATIENCE:-100}"
LR="${LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0001}"
MEMORY_SIZE="${MEMORY_SIZE:-8}"
MEMORY_HEADS="${MEMORY_HEADS:-4}"
STATE_DIM="${STATE_DIM:-128}"
DTPP_DROPOUT="${DTPP_DROPOUT:-0.1}"
PROMPT_SCALE="${PROMPT_SCALE:-0.25}"

python -m py_compile model_pre.py model_fine.py \
  experiments/urbanpg_standalone_20261130/train_standalone.py \
  experiments/urbanpg_standalone_20261130/diagnostics.py \
  experiments/dtpp_dynamic_prompt_20261130/selfcheck.py

python experiments/dtpp_dynamic_prompt_20261130/selfcheck.py

mkdir -p "$OUT"
python - "$SRC" "$OUT" "$DEVICE" "$DATASET" "$SEEDS" <<'PY'
import hashlib,json,os,pathlib,platform,subprocess,sys
import torch
src,out,device,dataset,seeds=sys.argv[1:]
h=hashlib.sha256()
with open(src,"rb") as f:
    for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
try: commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
except Exception: commit=None
record={
 "source_checkpoint":str(pathlib.Path(src).resolve()),
 "source_checkpoint_sha256":h.hexdigest(),
 "git_commit":commit,
 "dataset":dataset,
 "seeds":[int(x) for x in seeds.split()],
 "device":device,
 "python":platform.python_version(),
 "torch":torch.__version__,
 "cuda":torch.version.cuda,
 "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
 "train_only_for_adaptation":True,
 "validation_only_for_checkpoint_selection":True,
 "test_used_only_after_training":True,
 "arms":["baseline","dtpp"],
}
pathlib.Path(out,"run_manifest.json").write_text(json.dumps(record,indent=2),encoding="utf8")
print("[RUN MANIFEST]",json.dumps(record,ensure_ascii=False))
PY

for SEED in $SEEDS; do
  for ARM in baseline dtpp; do
    echo "============================================================"
    echo "[RUN] dataset=$DATASET seed=$SEED arm=$ARM"
    SAVE="$OUT/$ARM/seed$SEED/"
    mkdir -p "$SAVE"
    EXTRA=()
    if [[ "$ARM" == "dtpp" ]]; then
      EXTRA+=(--dtpp_memory_size "$MEMORY_SIZE"
              --dtpp_memory_heads "$MEMORY_HEADS"
              --dtpp_state_dim "$STATE_DIM"
              --dtpp_dropout "$DTPP_DROPOUT"
              --dtpp_prompt_scale "$PROMPT_SCALE")
    fi
    python -u experiments/urbanpg_standalone_20261130/train_standalone.py \
      --standalone "$ARM" \
      --data "$DATASET" \
      --device "$DEVICE" \
      --seed "$SEED" \
      --batch_size "$BATCH_SIZE" \
      --steps_per_epoch "$STEPS_PER_EPOCH" \
      --epochs "$EPOCHS" \
      --es_patience "$PATIENCE" \
      --learning_rate "$LR" \
      --weight_decay "$WEIGHT_DECAY" \
      --diag_step_stride 1 \
      --diag_probe_windows 64 \
      --workers 0 \
      --pretrained_weights_path "$SRC" \
      --save "$SAVE" \
      "${EXTRA[@]}" \
      2>&1 | tee "$SAVE/train_console.log"
  done
done

python experiments/dtpp_dynamic_prompt_20261130/analyze_dtpp.py --root "$OUT" --dataset "$DATASET" --seeds "$SEEDS"
echo "[DONE] DTPP controlled runs saved to $OUT"
