# UrbanPG ReAugment D0/D1 — controlled experiments (2026-11-30)

Base branch: `urbanpg-reaugment-promptgain`. No PMME/STDN files modified.

## Important discrepancy

The source on the base branch supports `--augmented_pt` with externally saved tensors. It does **not** include the `reaugment_prompt.py` implementation seen in the uploaded 2026-11-30 execution trace. Therefore, this branch **does not claim to reproduce or alter VMAE/GRPO generation**. Export the actual `synthetic_x/y` payload from the running server, or commit its generator code separately before GRPO algorithm edits.

## Corrected experimental protocol

1. **D0 — artifact preflight (NO training):** audit TRAIN-only synthetic tensors, scaling, time markers, boundaries and distribution; run for CAD5 and CAD3. Do not proceed if obvious numerical corruption is found.
2. **E0 — real only:** fixed 32 steps/epoch, seed 6666, same pretrained source checkpoint.
3. **E1 — VMAE-only:** `--augmented_pt /path/to/vmae_only_train.pt --synthetic_ratio 0.25 --aug_weight 0.25`.
4. **E2 — VMAE+GRPO:** `--augmented_pt /path/to/grpo_train.pt --synthetic_ratio 0.25 --aug_weight 0.25`.
5. **E3 — GRPO 75%:** same GRPO payload but `--synthetic_ratio 0.75 --aug_weight 0.25`.

Use identical `--steps_per_epoch 32`, `--batch_size 16`, `--seed 6666`, checkpoint, hyperparameters and validation set for E0–E3. Re-run the original baseline under this budget: previous MAE values are historical references, **not necessarily budget-matched**.

## Execution (run from UrbanPG_few_shot_github)

```bash
python experiments/reaugment_d0/audit_synthetic.py --data CAD5_few_shot \
 --synthetic /path/to/grpo_train.pt --output experiments/reaugment_d0/cad5_audit.json

SRC=/path/to/source_pretrain/best_model.pth
COMMON="--device cuda:0 --data CAD5_few_shot --batch_size 16 --steps_per_epoch 32 --seed 6666 --epochs 500 --es_patience 100 --pretrained_weights_path $SRC"

python train_fine.py $COMMON --save ./runs/reaugment_d1/E0/
python train_fine.py $COMMON --augmented_pt /path/to/vmae_only_train.pt --synthetic_ratio 0.25 --aug_weight 0.25 --save ./runs/reaugment_d1/E1/
python train_fine.py $COMMON --augmented_pt /path/to/grpo_train.pt --synthetic_ratio 0.25 --aug_weight 0.25 --save ./runs/reaugment_d1/E2/
python train_fine.py $COMMON --augmented_pt /path/to/grpo_train.pt --synthetic_ratio 0.75 --aug_weight 0.25 --save ./runs/reaugment_d1/E3/
```

**Artifact schema:** Torch-saved `dict(x=FloatTensor[N,12,nodes,3], y=FloatTensor[N,12,nodes,1], meta={"train_only": True, "data_dir": "CAD5_few_shot"})`. Data must already use the same representation as the native `TrafficFlowDataset`; preserve the original time markers. Do not use validation or test windows to build synthetic data.

### Controls and evidence

- The training loop uses exactly 32 optimizer updates per epoch in all arms via seeded replacement sampling; effective synthetic fraction is computed over all steps.
- Each sample's loss is weighted by original real=1 and optional synthetic=`aug_weight`, as already implemented on the base branch; this is **not** `Lreal + alpha*Lsynth` with separately averaged groups, so distinguish sampling ratio from loss weighting.
- Checkpoints and early stopping use validation MAE **only**. Testing happens once after training, eliminating an existing test-selection leakage in the base branch.
- Repeated CAD5 seeds (6666, 1, 2026) and CAD3 confirmation should follow only after D0 and initial E1/E2 comparison; do not select configurations by test MAE.
- If D0 flags scaling anomalies, fix the generator/serialization source first; do not artificially clip extreme values and claim correction.
- GRPO group reward variance, parameter gradient/change and pre/post quality still require the actual missing `reaugment_prompt.py` implementation.

## Changes to baseline

`train_fine.py`: introduced `--seed`, `--synthetic_ratio`, `--steps_per_epoch`, deterministic synthetic/real batch mixing and validation-only model selection. Added a standalone synthetic artifact auditor. No generator or predictive backbone architecture changes.
