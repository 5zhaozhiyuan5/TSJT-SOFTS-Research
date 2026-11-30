#!/usr/bin/env bash
set -euo pipefail
BASE=/home/zhaozhiyuan/urbanpg_standalone_faf_oats_sempo_20261130
CODE="$BASE/source/UrbanPG_few_shot_github"
SRC=/home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth
PYTHON=/home/zhaozhiyuan/urbanpg_env/bin/python
CITY=CAD5_few_shot
SEED=6666
DEVICE=cuda:0
ROOT="$CODE/experiments/urbanpg_standalone_20261130/outputs/$CITY/seed$SEED"
cd "$CODE"
mkdir -p "$ROOT"
"$PYTHON" - "$SRC" "$CITY" "$SEED" "$ROOT" <<'PY'
import hashlib,json,pathlib,sys,time,torch
source,city,seed,root=sys.argv[1:]
h=hashlib.sha256()
with open(source,"rb") as f:
    for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
obj={"source_checkpoint":str(pathlib.Path(source).resolve()),"source_sha256":h.hexdigest(),
     "city":city,"seed":int(seed),"arms":["FAF","OATS","SEMPO"],
     "synthetic_artifact":None,"ReAugment_used":False,
     "git_commit":"06c0c4ceaf7f10114c3d262f6011c3618d7f2cdd",
     "torch":torch.__version__,"cuda":torch.version.cuda,
     "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
     "timestamp_unix":time.time()}
pathlib.Path(root,"run_manifest.json").write_text(json.dumps(obj,indent=2),encoding="utf8")
print("[manifest]",json.dumps(obj),flush=True)
PY
for ARM in FAF OATS SEMPO; do
  case "$ARM" in
    FAF) mode=faf ;;
    OATS) mode=oats ;;
    SEMPO) mode=sempo ;;
  esac
  mkdir -p "$ROOT/$ARM"
  "$PYTHON" -u experiments/urbanpg_standalone_20261130/train_standalone.py \
    --standalone "$mode" --data "$CITY" --device "$DEVICE" --seed "$SEED" \
    --batch_size 16 --steps_per_epoch 32 --epochs 500 \
    --es_patience 100 --workers 0 \
    --pretrained_weights_path "$SRC" \
    --synthetic_ratio 0 --aug_weight 0 \
    --save "$ROOT/$ARM/finetune/" \
    2>&1 | tee "$ROOT/$ARM/train.log"
done
"$PYTHON" experiments/urbanpg_standalone_20261130/collect.py --root "$ROOT" --city "$CITY"
"$PYTHON" experiments/urbanpg_standalone_20261130/analyze.py --root "$ROOT" --city "$CITY"
echo "[complete] standalone runs in $ROOT"
