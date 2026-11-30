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
# Fail before any GPU run if source checkpoint / old artifacts are inconsistent.
python - "$SRC" "$OLDROOT" "$ROOT" "$CITY" "$SEED" "$ARMS" <<'PY'
import hashlib, json, pathlib, subprocess, sys, time
src, oldroot, root, city, seed, arms = sys.argv[1:]
def hashfile(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):h.update(chunk)
    return h.hexdigest()
checkpoint_hash=hashfile(src)
report={"city":city,"seed":int(seed),"arms":arms.split(),
        "source_checkpoint":str(pathlib.Path(src).resolve()),
        "source_sha256":checkpoint_hash,"timestamp_unix":time.time()}
try:report["git_commit"]=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
except Exception:report["git_commit"]=None
for arm, old in [("F1","E1"),("F2","E2")]:
    if arm not in arms.split():continue
    prior=pathlib.Path(oldroot)/old
    artifact=prior/"synthetic.pt"
    config=prior/"finetune"/city/"config.json"
    if not artifact.exists():raise SystemExit("MISSING original artifact: "+str(artifact))
    if not config.exists():raise SystemExit("MISSING original config: "+str(config))
    old_config=json.loads(config.read_text(encoding="utf8"))["args"]
    if pathlib.Path(old_config["pretrained_weights_path"]).resolve()!=pathlib.Path(src).resolve():
        raise SystemExit("Source checkpoint path mismatch for "+arm)
    if int(old_config["seed"])!=int(seed) or old_config["data"].split("/")[-1]!=city:
        raise SystemExit("Historical seed or city mismatch for "+arm)
    if float(old_config["synthetic_ratio"])!=.25 or float(old_config["aug_weight"])!=.25:
        raise SystemExit("Historical augmentation protocol mismatch for "+arm)
    report[arm]={"from":old,"artifact_sha256":hashfile(artifact)}
pathlib.Path(root,"run_manifest.json").write_text(json.dumps(report,indent=2),encoding="utf8")
print(json.dumps(report,indent=2))
PY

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
