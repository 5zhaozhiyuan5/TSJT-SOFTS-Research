#!/usr/bin/env bash
set -euo pipefail
# Execute in UrbanPG_few_shot_github. This run NEVER loads ReAugment.
: "${SRC:?Set SRC=/path/to/source_pretrain_best_model.pth}"
test -f "$SRC" || { echo "Source pretrained checkpoint not found: $SRC" >&2; exit 2; }
CITY="${CITY:-CAD5_few_shot}"
SEED="${SEED:-6666}"
DEVICE="${DEVICE:-cuda:0}"
ROOT="${ROOT:-experiments/urbanpg_standalone_20261130/outputs/$CITY/seed$SEED}"
ARMS="${ARMS:-FAF OATS SEMPO}"
mkdir -p "$ROOT"
python -m py_compile experiments/urbanpg_standalone_20261130/train_standalone.py \
  experiments/urbanpg_standalone_20261130/modules.py \
  experiments/urbanpg_standalone_20261130/diagnostics.py \
  experiments/urbanpg_standalone_20261130/analyze.py
python experiments/urbanpg_standalone_20261130/selfcheck.py
python - "$SRC" "$CITY" "$SEED" "$ARMS" "$ROOT" <<'PY'
import hashlib, json, pathlib, subprocess, sys, time, torch
source,city,seed,arms,root=sys.argv[1:]
h=hashlib.sha256()
with open(source,"rb") as f:
    for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
try:git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
except Exception:git=None
obj={"source_checkpoint":str(pathlib.Path(source).resolve()),
     "source_sha256":h.hexdigest(),"city":city,"seed":int(seed),
     "arms":arms.split(),"synthetic_artifact":None,"ReAugment_used":False,
     "git_commit":git,"torch":torch.__version__,"cuda":torch.version.cuda,
     "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
     "timestamp_unix":time.time()}
pathlib.Path(root,"run_manifest.json").write_text(json.dumps(obj,indent=2),encoding="utf8")
print("[manifest]",json.dumps(obj))
PY
for ARM in $ARMS; do
  case "$ARM" in
    FAF) mode=faf ;;
    OATS) mode=oats ;;
    SEMPO) mode=sempo ;;
    *) echo "Unknown arm: $ARM" >&2; exit 2 ;;
  esac
  mkdir -p "$ROOT/$ARM"
  python -u experiments/urbanpg_standalone_20261130/train_standalone.py \
    --standalone "$mode" --data "$CITY" --device "$DEVICE" --seed "$SEED" \
    --batch_size 16 --steps_per_epoch 32 --epochs 500 \
    --es_patience 100 --workers 0 \
    --pretrained_weights_path "$SRC" \
    --synthetic_ratio 0 --aug_weight 0 \
    --save "$ROOT/$ARM/finetune/" \
    2>&1 | tee "$ROOT/$ARM/train.log"
done
python experiments/urbanpg_standalone_20261130/collect.py --root "$ROOT" --city "$CITY"
python experiments/urbanpg_standalone_20261130/analyze.py --root "$ROOT" --city "$CITY"
echo "[complete] standalone runs in $ROOT"
