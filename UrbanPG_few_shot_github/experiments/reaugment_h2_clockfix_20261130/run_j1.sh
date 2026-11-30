#!/usr/bin/env bash
set -euo pipefail
# Run from UrbanPG_few_shot_github.
# Uses completed H2 synthetic.pt + generator/UrbanPG/anchor_top_variance.pt,
# not a new Model Zoo/VMAE/GRPO run.
: "${SRC:?Export SRC path to original seed6666 source checkpoint}"
test -f "$SRC" || { echo "[missing] pretrained source $SRC" >&2; exit 2; }
CITY="${CITY:-CAD5_few_shot}"
SEED="${SEED:-6666}"
DEVICE="${DEVICE:-cuda:0}"
H2ROOT="${H2ROOT:-experiments/reaugment_prompt_zoo_20261130/outputs/$CITY/seed$SEED/H2}"
ROOT="${ROOT:-experiments/reaugment_h2_clockfix_20261130/outputs/$CITY/seed$SEED}"
H2_SYN="${H2_SYN:-$H2ROOT/synthetic.pt}"
H2_ANCHORS="${H2_ANCHORS:-$H2ROOT/generator/UrbanPG/anchor_top_variance.pt}"
ARMS="${ARMS:-C0 C1 J1}"
if [[ "$CITY" != CAD5_few_shot || "$SEED" != 6666 ]]; then
  echo "J1 controlled comparison currently supports CAD5 seed6666, matching original H2" >&2
  exit 2
fi
test -f "$H2_SYN" || { echo "[missing] Original H2 synthetic.pt: $H2_SYN" >&2; exit 2; }
test -f "$H2_ANCHORS" || {
  echo "[missing] Original H2 anchor checkpoint: $H2_ANCHORS" >&2
  echo "Find anchor_top_variance.pt in original H2 generator directory; override H2_ANCHORS." >&2
  exit 2
}
mkdir -p "$ROOT"
python -m py_compile experiments/reaugment_h2_clockfix_20261130/prepare_j1.py \
  experiments/reaugment_h2_clockfix_20261130/train_clockfix.py \
  experiments/reaugment_h2_clockfix_20261130/collect.py
python experiments/reaugment_h2_clockfix_20261130/selfcheck.py
python experiments/reaugment_h2_clockfix_20261130/prepare_j1.py \
  --h2 "$H2_SYN" --anchors "$H2_ANCHORS" \
  --out "$ROOT/J1/synthetic_clockfix.pt" --seed "$SEED" \
  2>&1 | tee "$ROOT/prepare_j1.log"

python - "$SRC" "$H2_SYN" "$H2_ANCHORS" "$ROOT" "$ARMS" <<'PY'
import hashlib,json,pathlib,platform,subprocess,sys,torch
source,h2,anchors,root,arms=sys.argv[1:]
def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()
try:
    git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
except Exception:
    git=None
p={"source_checkpoint_sha256":sha256(source),
   "original_h2_synthetic_sha256":sha256(h2),
   "original_h2_anchor_sha256":sha256(anchors),
   "j1_repaired_synthetic_sha256":sha256(pathlib.Path(root)/"J1"/"synthetic_clockfix.pt"),
   "arms":arms.split(),"seed":6666,"city":"CAD5_few_shot",
   "base_training":"train_fine.py", "generation_reused":True,
   "model_weekday_decoder_corrected":True,
   "source_checkpoint":str(pathlib.Path(source).resolve()),
   "original_h2_synthetic":str(pathlib.Path(h2).resolve()),
   "original_h2_anchor":str(pathlib.Path(anchors).resolve()),
   "git_commit":git,"python":platform.python_version(),
   "torch":torch.__version__,"cuda":torch.version.cuda,
   "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
(pathlib.Path(root)/"run_manifest.json").write_text(json.dumps(p,indent=2),encoding="utf8")
print("[manifest]",json.dumps(p))
PY

# Three-way controlled comparison:
# C0: corrected weekday embedding, REAL ONLY.
# C1: corrected embedding + ORIGINAL H2 synthetic.pt (weekday still zeros).
# J1: corrected embedding + same H2 flow/label, restored synthetic weekday.
for ARM in $ARMS; do
  mkdir -p "$ROOT/$ARM"
  EXTRA=()
  case "$ARM" in
    C0) EXTRA=(--synthetic_ratio 0 --aug_weight 0) ;;
    C1) EXTRA=(--augmented_pt "$H2_SYN" --synthetic_ratio 0.25 --aug_weight 0.25) ;;
    J1) EXTRA=(--augmented_pt "$ROOT/J1/synthetic_clockfix.pt" --synthetic_ratio 0.25 --aug_weight 0.25) ;;
    *) echo "[invalid] ARMS must contain C0 C1 J1" >&2; exit 2 ;;
  esac
  echo "[run] $ARM"
  python -u experiments/reaugment_h2_clockfix_20261130/train_clockfix.py \
    --data "$CITY" --device "$DEVICE" --seed "$SEED" \
    --batch_size 16 --steps_per_epoch 32 --epochs 500 --es_patience 100 \
    --workers 0 --pretrained_weights_path "$SRC" \
    "${EXTRA[@]}" --save "$ROOT/$ARM/finetune/" \
    2>&1 | tee "$ROOT/$ARM/train.log"
done
python experiments/reaugment_h2_clockfix_20261130/collect.py --root "$ROOT" --city "$CITY"
echo "[done] $ROOT"
