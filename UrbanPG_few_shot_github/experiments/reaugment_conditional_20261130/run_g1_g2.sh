#!/usr/bin/env bash
set -euo pipefail
# Run in UrbanPG_few_shot_github. Reuse generated E1 synthetic.pt, do NOT regenerate.
: "${SRC:?Set SRC to the original source-pretrained UrbanPG checkpoint}"
test -f "$SRC" || { echo "Missing SRC checkpoint" >&2; exit 2; }
DATA="${DATA:-CAD5_few_shot}"
SEED="${SEED:-6666}"
DEVICE="${DEVICE:-cuda:0}"
OLDROOT="${OLDROOT:-experiments/reaugment_promptgain_20261130/outputs/$DATA/seed$SEED}"
ROOT="${ROOT:-experiments/reaugment_conditional_20261130/outputs/$DATA/seed$SEED}"
ARMS="${ARMS:-G1 G2}"
SOURCE="$OLDROOT/E1/synthetic.pt"
test -f "$SOURCE" || { echo "Missing E1 generated synthetic artifact: $SOURCE" >&2; exit 2; }
mkdir -p "$ROOT"
python - "$SRC" "$SOURCE" "$ROOT" "$OLDROOT" "$DATA" "$SEED" "$ARMS" <<'PY'
import hashlib, json, pathlib, subprocess, sys, time
src, synth, out, oldroot, city, seed, arms = sys.argv[1:]
def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1048576),b""):h.update(block)
    return h.hexdigest()
cfg_file=pathlib.Path(oldroot)/"E1"/"finetune"/city/"config.json"
if cfg_file.is_file():
    cfg=json.loads(cfg_file.read_text(encoding="utf8"))["args"]
    if pathlib.Path(cfg["pretrained_weights_path"]).resolve()!=pathlib.Path(src).resolve() or int(cfg["seed"])!=int(seed):
        raise SystemExit("E1 reference checkpoint or seed mismatch")
    if float(cfg["aug_weight"])!=.25 or float(cfg["synthetic_ratio"])!=.25:
        raise SystemExit("E1 augmentation training differs from this experiment")
else:
    print("WARNING: Historical E1 config missing; comparison must be treated as provisional.")
try:git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
except Exception:git=None
report={"city":city,"seed":int(seed),"arms":arms.split(),"source_pretrain":str(pathlib.Path(src).resolve()),
        "source_pretrain_sha256":digest(src),"source_synthetic":str(pathlib.Path(synth).resolve()),
        "source_synthetic_sha256":digest(synth),"git_commit":git,"started_unix":time.time()}
pathlib.Path(out,"run_manifest.json").write_text(json.dumps(report,indent=2),encoding="utf8")
print(json.dumps(report,indent=2))
PY

for arm in $ARMS; do
  case "$arm" in
    G1|G2) ;;
    *) echo "Unsupported arm: $arm" >&2; exit 3;;
  esac
  mkdir -p "$ROOT/$arm"
  python -u experiments/reaugment_conditional_20261130/make_conditional.py \
    --input "$SOURCE" --out "$ROOT/$arm/synthetic.pt" \
    --data "$DATA" --arm "$arm" --k 5 --blend 0.5 --keep_fraction 0.5 \
    2>&1 | tee "$ROOT/$arm/build.log"
  python -u experiments/reaugment_d0/audit_synthetic.py \
    --data "$DATA" --synthetic "$ROOT/$arm/synthetic.pt" \
    --output "$ROOT/$arm/audit.json" \
    2>&1 | tee "$ROOT/$arm/audit.log"
  python -u train_fine.py \
    --data "$DATA" --device "$DEVICE" --seed "$SEED" \
    --batch_size 16 --steps_per_epoch 32 --epochs 500 --es_patience 100 --workers 0 \
    --pretrained_weights_path "$SRC" \
    --augmented_pt "$ROOT/$arm/synthetic.pt" --synthetic_ratio 0.25 --aug_weight 0.25 \
    --save "$ROOT/$arm/finetune/" \
    2>&1 | tee "$ROOT/$arm/finetune.log"
done

python experiments/reaugment_conditional_20261130/collect.py \
  --root "$ROOT" --oldroot "$OLDROOT" --city "$DATA"
