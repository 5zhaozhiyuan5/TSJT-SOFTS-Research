# UrbanPG × ReAugment: repaired-synthetic controlled study

## Why only F1/F2 now?

Previous **CAD5 seed6666** experiments already established: real-only E0 test MAE **12.815503**, E1 original zoo-reward GRPO test MAE **12.876316**, E2 virtual PromptGain test MAE **12.871607**, E3 gradient reward test MAE **12.946834**. Do NOT rerun E0.

Audits found synthetic inverse-scaled negative flow fractions of approximately 14%-22% and synthetic weekday raw value 0. HOWEVER original UrbanPG `TemporalEmbedding.forward()` indexes weekday with `.long()` directly, while real `processed_data` weekday appears stored in a fractional scale. Therefore **both real and synthetic weekday model indices can be 0**. Changing the synthetic clock alone would not repair the underlying model and could silently change the treatment condition. The repair tool explicitly audits real/synthetic original weekday values and *actual* `.long()` model indices and leaves clock unchanged.

This round isolates **physically impossible generated flow** before any further GRPO innovation.

## Two new full finetune arms, NO generator retraining

| Arm | Source generated artifact (same seed6666 run) | Only change | Reference |
| --- | --- | --- | --- |
| F1 | E1 synthetic.pt; Model Zoo + VMAE + original GRPO | Clamp history and future flow to the **TRAIN-scaler equivalent of physical flow=0** | E1; compare also with E0 |
| F2 | E2 synthetic.pt; Model Zoo + VMAE + virtual PromptGain | Exactly the same clamp | E2; F2 vs F1 tests PromptGain under repaired data |

**F1 vs E1** isolates repair on original GRPO. **F2 vs E2** isolates repair with virtual PromptGain. **F2 vs F1** tests PromptGain in repaired data (generators still differ in their reward but all other settings match). No E0 rerun and no unnecessary VMAE/GRPO retraining.

Correction is exactly `x_flow = max(x_flow, -train_mean/train_std)` and likewise `y_flow`. No clipping of normalized negatives above the floor; clock channels are copied bit-for-bit. The input generated artifacts are never overwritten.

### F3 (deferred; a separate mechanistic investigation)

Before a time-encoding ablation, inspect `repair_audit.json`:
- real and synthetic raw weekday values;
- weekday indices *actually used* by the unchanged model (`LongTensor`).
- If both model-index sets equal `[0]`, do **not** run a synthetic-clock-only experiment; it changes nothing meaningful.
- Testing a corrected full weekday embedding demands a **matched real-only comparator trained with the same corrected temporal code**, since it changes the feature interpretation for real data as well. This is a distinct model change, not a ReAugment-only data repair. Defer unless the goal expands to changing UrbanPG temporal prompts.

## Run from `UrbanPG_few_shot_github/`

```bash
export SRC=/home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth
export OLDROOT=experiments/reaugment_promptgain_20261130/outputs/CAD5_few_shot/seed6666
bash experiments/reaugment_repair_20261130/run_f1_f2.sh
```

If only F1 or F2 is desired, set `ARMS="F1"` or `ARMS="F2"`.

Existing E1 and E2 **synthetic.pt** files must be present in `OLDROOT`; the uploaded JSON audit reports are *not* sufficient to reconstruct those tensors. Fail fast if not available. No new source pretraining, no generator retraining.

## Full diagnostics

- `F1/F2/repair_audit.json`: artifact hashes, train scaler, physical lower bound, percentage of history/future clipped, min/mean/std before and after, boundary jump mean/P99, weekday raw values and actual model indices.
- `F1/F2/audit.json`: full original-vs-synthetic statistics after repair (including original-scale negative fractions).
- `F1/F2/finetune/CAD5_few_shot/config.json`: identical training parameters, checkpoint path, data sizes, scaler.
- `F1/F2/finetune/CAD5_few_shot/epoch_metrics.jsonl`: per-epoch real/synthetic MAE, validation MAE, sampling counts, gradient norm, time, peak allocated GPU memory.
- `F1/F2/finetune/CAD5_few_shot/train.csv`, `test.csv`, `final_summary.json`: horizon-level and final model evaluation, best epoch selected by validation.
- `repair_summary.csv` / `repair_summary.json`: F1 vs historical E1 and F2 vs historical E2.

For all four historical/new arms, continue using the same source checkpoint, seed6666, batch size16, 32 optimizer steps/epoch, 25% synthetic sampling, weight0.25, 500 maximum epochs, patience100, unchanged training/validation/test split. We only make test statements **after** choosing the best validation model for each arm. Avoid further adaptive test-set tuning; ideally evaluate on a second seed and city after a promising result.

## Interpretation gate

- First, verify source checkpoint hash, source artifact identity, unchanged temporal covariates, finite tensors and zero inverse-scaled negative flow.
- If F1 improves over E1 and F2 over E2 on validation, nonnegative repair is beneficial; if either beats E0 (12.815503 test MAE), it merits replication across seeds.
- If F1/F2 still fail, do not conclude that GRPO cannot work: examine synthetic history–future conditional relation instead of increasing synthetic percentage, adding modules or blindly increasing reward weight.

**Caveat:** the scripts are committed and reviewable; they have not been executed on the user's GPU server in this turn.
