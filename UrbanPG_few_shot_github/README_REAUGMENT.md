# UrbanPG × ReAugment × PromptGain

This experimental integration extends the **official UrbanPG few-shot** pipeline
without changing `model_fine.py`, STCA, RPR, the shared Backbone or its frozen
transfer protocol. It vendors the **official ICML 2026 ReAugment code** under
`third_party/ReAugment/` (license retained) and adds a target-city adapter.

## What is implemented

1. **Model Zoo**: ReAugment's cross-validation iTransformer ensemble ranks the
   *target TRAIN support* windows by prediction-error variance.
2. **VMAE**: the official masked variational generator learns over the *joint*
   12-step history and 12-step future flow sequence and produces 12-to-12
   synthetic flow/label pairs.
3. **GRPO**: retains ReAugment's original ensemble-variance / reconstruction
   reward. The new **PromptGain** term additionally performs a **virtual
   one-step, Prompt-only SGD update** with each generated candidate minibatch
   and measures MAE change on a **chronologically later, embargoed subset of
   the target TRAIN split**. The Backbone stays frozen.
4. **UrbanPG fine-tuning**: the original Ranger/MAE loop optionally mixes real
   and synthetic target-city windows with separately weighted losses. The
   original model architecture, validation and test loaders are unchanged.

This is **not** a verbatim reproduction of the paper's benchmarks: it is a
cross-city adaptation for UrbanPG, including a new PromptGain reward.

## Usage

Run from `UrbanPG_few_shot_github/` in your **existing UrbanPG environment**.
ReAugment additionally requires `scikit-learn`, `einops`, and
`reformer-pytorch` (official dependency list:
`third_party/ReAugment/requirements.txt`). Do **not** blindly replace your
working CUDA/PyTorch installation with the older pinned requirements.

1. **Generate synthetic data** (pretrained Backbone checkpoint must exist):

```bash
python reaugment_urbanpg.py \
  --data ./data/CAD3_few_shot \
  --out ./reaugment_runs/CAD3/augmented_urbanpg.pt \
  --pretrained_weights_path ./logs/YOUR_PRETRAIN_RUN/best_model.pth \
  --gain_weight 0.2 --device cuda
```

2. **Fine-tune UrbanPG** using both real and generated data:

```bash
python train_fine.py --data CAD3_few_shot \
  --pretrained_weights_path ./logs/YOUR_PRETRAIN_RUN/best_model.pth \
  --augmented_pt ./reaugment_runs/CAD3/augmented_urbanpg.pt \
  --aug_weight 0.25
```

Use `CAD5_few_shot` in both commands for CA-D5. To reproduce the existing
UrbanPG behavior, omit `--augmented_pt` in `train_fine.py`.

## Ablations

- **B0**: `train_fine.py` without `--augmented_pt` (official UrbanPG).
- **B1**: generate with `--gain_weight 0` (ReAugment original GRPO reward)
  and fine-tune with the generated artifact.
- **B2**: generate with `--gain_weight 0.2` (ReAugment + PromptGain) and
  fine-tune with the same `--aug_weight` and seed as B1.
- **B3**: compare `--aug_weight 0.1,0.25,0.5` and different target sample
  budgets (chronological, leakage-free splits).

The metadata sidecar `augmented_urbanpg.json` records seed, data directory,
support size, feedback query size, feedback embargo and synthetic count.
Model-zoo, VMAE, GRPO and PromptGain rewards are printed during generation.

## Data / no-leakage rules

- Read only `index_in_12_out_12.pkl["train"]` and
  `data_in_12_out_12.pkl["processed_data"]` for generator training.
- Allocate the **latest 20% of TRAIN windows** to PromptGain's internal query,
  with a **24-window embargo**. Do not feed the original validation/test
  windows or their future labels into the generator.
- The resulting synthetic traffic values `x[...,0]` and `y[...,0]` remain
  in the UrbanPG preprocessed/normalized scale. All clock covariates are copied
  from the real anchor windows and restored as `[flow, TOD, weekday]`.
- ReAugment's synthetic `y` is **not a measured ground truth**; keep
  `--aug_weight` below the real-data weight.
- Neither the paper's published MAE improvements nor the gain of this UrbanPG
  adaptation have been reproduced in this branch. Run multi-seed ablations
  and inspect synthetic sequence quality before making performance claims.

## Files

| File | Purpose |
| --- | --- |
| `third_party/ReAugment/` | Unmodified upstream official ReAugment + MIT license |
| `reaugment_urbanpg.py` | UrbanPG training-window adapter and optional PromptGain reward |
| `train_fine.py` | Optional real+synthetic weighted fine-tuning, original behavior by default |
| `tests/test_reaugment_adapter.py` | Synthetic clock/channel and leakage-aware split unit tests |

### Implementation limits

PromptGain measures a **single virtual gradient step** on a small independent
training block, not the gain after full target-domain optimization. Its reward
is added to the original ReAugment ensemble reward, with adjustable weight.
This is an **experimental research component**, not a guarantee of improved
UrbanPG accuracy. A target city with too few windows for the embargo and
model zoo is rejected with an explicit error instead of silently leaking data.

ReAugment upstream: https://github.com/ironllen/ReAugment

Paper: https://proceedings.mlr.press/v306/yuan26i.html
