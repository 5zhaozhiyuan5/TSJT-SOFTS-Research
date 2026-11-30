#!/usr/bin/env bash
set -euo pipefail
# Run from UrbanPG_few_shot_github. No E0/E1/E2/G1/G2 reruns.
: "${SRC:?Set SRC=/absolute/path/to/seed6666_source_pretrain/best_model.pth}"
test -f "$SRC" || { echo "Checkpoint not found: $SRC" >&2; exit 2; }
DATA="${DATA:-CAD5_few_shot}"
SEED="${SEED:-6666}"
DEVICE="${DEVICE:-cuda:0}"
ROOT="${ROOT:-experiments/reaugment_prompt_zoo_20261130/outputs/$DATA/seed$SEED}"
ARMS="${ARMS:-H1 H2}"
mkdir -p "$ROOT"
python - "$SRC" "$ROOT" "$DATA" "$SEED" "$ARMS" <<'PY'
import hashlib, json, pathlib, platform, subprocess, sys, time
src, root, city, seed, arms = sys.argv[1:]
def sha256(p):
    h = hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()
def sh(*args):
    try:return subprocess.check_output(args, text=True,stderr=subprocess.DEVNULL).strip()
    except Exception:return None
import torch
d={"timestamp_unix":time.time(),"dataset":city,"seed":int(seed),"arms":arms.split(),
   "source_checkpoint":str(pathlib.Path(src).resolve()),"source_sha256":sha256(src),
   "git_commit":sh("git","rev-parse","HEAD"),"python":platform.python_version(),
   "torch":torch.__version__,"cuda":torch.version.cuda,
   "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
pathlib.Path(root,"run_manifest.json").write_text(json.dumps(d,indent=2),encoding="utf8")
print("[manifest]", json.dumps(d))
PY
for ARM in $ARMS; do
  case "$ARM" in H1|H2) ;; *) echo "Unknown arm $ARM" >&2; exit 2 ;; esac
  mkdir -p "$ROOT/$ARM"
  python -u experiments/reaugment_prompt_zoo_20261130/run_prompt_zoo.py \
    --data "./data/$DATA" \
    --pretrained_weights_path "$SRC" \
    --arm "$ARM" --seed "$SEED" --device cuda \
    --model_zoo_size 3 --zoo_epochs 5 \
    --out "$ROOT/$ARM/synthetic.pt" \
    --work_dir "$ROOT/$ARM/generator" \
    --reward_log_path "$ROOT/$ARM/rewards.jsonl" \
    2>&1 | tee "$ROOT/$ARM/generate.log"
  python -u experiments/reaugment_d0/audit_synthetic.py \
    --data "$DATA" --synthetic "$ROOT/$ARM/synthetic.pt" \
    --output "$ROOT/$ARM/audit.json" \
    2>&1 | tee "$ROOT/$ARM/audit.log"
  python -u train_fine.py \
    --data "$DATA" --device "$DEVICE" --seed "$SEED" \
    --batch_size 16 --steps_per_epoch 32 --epochs 500 \
    --es_patience 100 --workers 0 \
    --pretrained_weights_path "$SRC" \
    --augmented_pt "$ROOT/$ARM/synthetic.pt" \
    --synthetic_ratio 0.25 --aug_weight 0.25 \
    --save "$ROOT/$ARM/finetune/" \
    2>&1 | tee "$ROOT/$ARM/finetune.log"
done
python experiments/reaugment_prompt_zoo_20261130/collect.py --root "$ROOT" --city "$DATA"
echo "Completed H1/H2 at $ROOT"
