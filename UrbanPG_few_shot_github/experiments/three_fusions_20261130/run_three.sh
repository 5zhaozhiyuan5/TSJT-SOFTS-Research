#!/usr/bin/env bash
set -euo pipefail
# Run from UrbanPG_few_shot_github/
: "${SRC:?Set SRC to the source-pretrained UrbanPG best_model.pth}"
test -f "$SRC" || { echo "Missing checkpoint $SRC" >&2; exit 2; }
DATA="${DATA:-CAD5_few_shot}"
SEED="${SEED:-6666}"
DEVICE="${DEVICE:-cuda:0}"
OLDROOT="${OLDROOT:-experiments/reaugment_promptgain_20261130/outputs/$DATA/seed$SEED}"
SYNTHETIC="${SYNTHETIC:-$OLDROOT/E1/synthetic.pt}"
ROOT="${ROOT:-experiments/three_fusions_20261130/outputs/$DATA/seed$SEED}"
ARMS="${ARMS:-FAF OATS SEMPO}"
test -f "$SYNTHETIC" || { echo "Missing ReAugment E1 synthetic file $SYNTHETIC" >&2; exit 2; }
mkdir -p "$ROOT"
python -m py_compile train_fine.py experiments/three_fusions_20261130/fusion_modules.py
python -u experiments/three_fusions_20261130/selfcheck.py

python - "$SRC" "$SYNTHETIC" "$ROOT" "$DATA" "$SEED" "$ARMS" <<'PY'
import hashlib, json, pathlib, sys, subprocess, time
import torch
src, synthetic, root, dataset, seed, arms = sys.argv[1:]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda:f.read(1048576), b""): h.update(block)
    return h.hexdigest()
payload=torch.load(synthetic,map_location="cpu",weights_only=True)
if payload.get("meta",{}).get("train_only") is not True:
    raise ValueError("Augmentation must be TRAIN-only")
if pathlib.Path(payload["meta"]["data_dir"]).name != dataset or int(payload["meta"]["seed"]) != int(seed):
    raise ValueError("Synthetic artifact city/seed mismatch")
try:
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
except Exception: commit=None
record={"dataset":dataset,"seed":int(seed),"arms":arms.split(),
        "source_checkpoint":str(pathlib.Path(src).resolve()),"source_checkpoint_sha256":sha(src),
        "synthetic_artifact":str(pathlib.Path(synthetic).resolve()),
        "synthetic_sha256":sha(synthetic),"train_only":True,"git_commit":commit,
        "torch":torch.__version__,"cuda":torch.version.cuda,
        "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "timestamp":time.time()}
pathlib.Path(root,"run_manifest.json").write_text(json.dumps(record,indent=2),encoding="utf8")
print("[manifest]",json.dumps(record))
PY
for ARM in $ARMS; do
  case "$ARM" in
    FAF) mode=faf ;;
    OATS) mode=oats ;;
    SEMPO) mode=sempo ;;
    *) echo "Unknown arm $ARM" >&2; exit 2 ;;
  esac
  mkdir -p "$ROOT/$ARM"
  python -u train_fine.py \
    --data "$DATA" --device "$DEVICE" --seed "$SEED" \
    --batch_size 16 --steps_per_epoch 32 --epochs 500 --es_patience 100 --workers 0 \
    --pretrained_weights_path "$SRC" \
    --augmented_pt "$SYNTHETIC" --synthetic_ratio 0.25 --aug_weight 0.25 \
    --fusion "$mode" --save "$ROOT/$ARM/finetune/" \
    2>&1 | tee "$ROOT/$ARM/finetune.log"
done
python experiments/three_fusions_20261130/collect.py --root "$ROOT" --city "$DATA"
echo "[complete] results in $ROOT"
