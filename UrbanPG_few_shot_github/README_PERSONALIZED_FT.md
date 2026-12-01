# UrbanPG Personalized Fine-tuning: Time-PEFT-inspired Prompt + FlashST-inspired Consistency

This experiment is an additive target-city fine-tuning branch. It does not
replace the UrbanPG general backbone or rewrite STCA.

## What is added

1. **Time-PEFT-inspired frequency-aware temporal prompt**
   (personalized_ft.py, FrequencyAwareTemporalPrompt): extracts target-history spectral features
   (real/imaginary spectrum, normalized spectral entropy and energy), then
   generates a bounded residual added to the existing target temporal prompt.
   The initial residual scale is small. It is not a replacement for the
   calendar prompt.

2. **FlashST-inspired traffic-pattern-aware cross-view consistency**
   (personalized_ft.py, traffic_pattern_aware_consistency_loss): makes a weak
   traffic-only view, keeps calendar features unchanged, and aligns the
   prompt-conditioned representations before the existing STCA. InfoNCE
   negatives are filtered using cosine similarity between first-difference
   traffic shapes; highly similar patterns are not forced apart.

3. **Diagnostic-rich runner** (train_fine_personalized.py): preserves the
   original train_fine.py, freezes the pretrained convolution/STCA/head,
   trains target node/time embeddings, the original RPR shared embedding, and
   enabled new parameters,
   selects the checkpoint using validation MAE, and evaluates test once
   after training.

4. **Optional personalized RevIN adapter** (`personalized_ft.py`,
   `PersonalizedRevIN`): computes input-window mean and variance per target
   node, applies a learnable per-node affine transform, and reverses the same
   statistics on forecasts. Enable it with `--use_revin_adapter`. For the
   consistency view, the original window's statistics are reused so the weak
   augmentation is not normalized away. This adapts the reversible
   normalization-and-denormalization idea from [RevIN (ICLR 2022)](https://openreview.net/pdf?id=cGDAkQo1C0p)
   to the target-node traffic channel.

5. **Optional node-by-horizon output calibration**
   (`personalized_ft.py`, `NodeHorizonOutputCalibration`): adds a bounded
   affine correction after the frozen regression head for each target node
   and forecast horizon. It starts as an identity mapping, preserves the
   pretrained backbone's input distribution, and uses shrinkage plus
   adjacent-horizon smoothness penalties. Enable it with
   `--use_output_calibration`; tune the penalties with `--calibration_l2` and
   `--calibration_horizon_smoothness`.

6. **Optional history-conditioned residual adapter**
   (`personalized_ft.py`, `HistoryConditionedResidualAdapter`): a shared small
   MLP reads causal per-node history summaries (last value, recent mean,
   slope, acceleration, and volatility) and predicts a bounded correction
   for each forecast horizon. A learned per-node gate personalizes that
   correction. The adapter adds to the frozen model output without changing
   the backbone input and starts with a zero correction. Enable it with
   `--use_history_adapter`.
   Its input-window-conditioned gate follows the shift-aware calibration
   direction in [DynaTTA (ICML 2025)](https://openreview.net/pdf?id=a399SmgWGl),
   while this supervised fine-tuning version uses no online test feedback.

7. **Optional late-horizon/RMSE objective** (`train_fine_personalized.py`):
   the default remains the original masked MAE objective. For controlled
   ablations, `--late_horizon_boost` linearly increases the loss weight toward
   later forecast steps, and `--rmse_loss_weight` mixes masked RMSE into the
   supervised objective. Checkpoints are still selected by validation MAE;
   validation and test metrics remain unweighted and are reported separately.

8. **Optional low-rank regression adapter** (`personalized_ft.py`,
   `LowRankRegressionAdapter`): adds a zero-initialized rank-r residual from
   the frozen STCA hidden representation to the frozen prediction head output.
   The pretrained head and backbone stay frozen; only the adapter learns a
   feature-conditioned correction. Enable it with `--use_regression_lora`,
   and set its capacity with `--regression_lora_rank` and
   `--regression_lora_alpha`. L2 shrinkage and adjacent-horizon smoothness are
   controlled by `--regression_lora_l2` and
   `--regression_lora_horizon_smoothness`.

9. **Optional EMA of personalization parameters** (`train_fine_personalized.py`):
   maintains an exponential moving average of all trainable target-specific
   parameters after each optimizer step. With `--ema_personalization`, the EMA
   weights are used for validation-based checkpoint selection and final test
   evaluation; training continues from the live optimizer parameters. Set the
   smoothing rate with `--ema_decay` (default 0.99).

## Run

From UrbanPG_few_shot_github:

~~~bash
python train_fine_personalized.py \
  --data CAD5_few_shot \
  --pretrained_weights_path ./logs/PATH_TO_SOURCE_PRETRAIN_RUN/best_model.pth \
  --device cuda:0 \
  --seed 6666 \
  --save_dir ./logs/urbanpg_personalized_cad5_seed6666
~~~

For CAD3, use --data CAD3_few_shot. The script resolves the official few-shot
folder and node count (CAD5: 211, CAD3: 480).

## Required ablations

Use the same seed, data split, source checkpoint, optimizer, and training
budget for every run.

| Run | Frequency prompt | Pattern consistency | RevIN adapter | Output calibration | History adapter | Command switch |
|---|---:|---:|---:|---:|---:|---|
| Fine-tuning control | off | off | off | off | off | --no_freq_prompt --no_consistency |
| Frequency only | on | off | off | off | off | --no_consistency |
| Consistency only | off | on | off | off | off | --no_freq_prompt |
| Full method | on | on | off | off | off | no disabling flags |
| RevIN ablation | varies | varies | on | off | off | --use_revin_adapter |
| Output calibration | varies | off | off | on | off | --use_output_calibration --no_consistency |
| History adapter | varies | off | off | off | on | --use_history_adapter --no_consistency |

The no-module run is the clean control under the same new runner. The untouched
official train_fine.py can additionally be reported as the repository's
original baseline, but do not compare checkpoints selected on test against
validation-selected checkpoints as if the selection protocols were identical.

## Diagnostic outputs

Each run creates a separate directory with:

- config.json: all arguments and resolved run settings.
- run.log: timestamped data/model/epoch/batch/final diagnostics.
- batch_metrics.jsonl: one structured record per training batch.
- epoch_metrics.csv: train and validation metrics plus averaged diagnostics.
- gradient_diagnostics.csv: per-epoch gradient norms, missing/zero gradients,
  and non-finite-gradient counters by parameter group.
- parameter_updates.csv: per-epoch parameter delta norms and relative changes
  for target node embeddings, target time embeddings, the RPR shared embedding,
  frequency prompt, and enabled adapters.
- valid_horizon_metrics.csv: validation MAE/RMSE/MAPE/WMAPE for every horizon
  and epoch.
- test_horizon_metrics.csv: final test metrics for every horizon.
- best_model.pth: best validation-MAE checkpoint.
- diagnostic_summary.json: best-epoch module-health flags, including near-zero
  frequency residual/gradient/update, inactive pattern InfoNCE, or insufficient
  dissimilar-pattern negatives.
- summary.json: final run summary, test metrics, and diagnostic summary.

Important diagnostics include frequency gate, spectral entropy/energy,
frequency residual norm and residual-to-calendar-prompt ratio; consistency
positive cosine, InfoNCE, pattern-similarity statistics, excluded-pair ratio,
negative-pattern ratio and valid-anchor ratio; augmentation magnitude; RPR
replacement probabilities and shared-embedding updates; gradient norms
before/after clipping; and module-wise parameter changes. A small loss alone is not evidence
that a new module is useful: inspect whether it receives gradients, updates
its parameters, and changes the prompt representation.

When output calibration is enabled, logs also include calibration scale and
bias ranges, mean correction size, gradient/update norms, and the weighted
shrinkage and horizon-smoothness penalties.

When the history adapter is enabled, logs include the learned node-gate mean,
per-batch correction magnitude, gradient/update norms, and regularization
terms.

When the regression LoRA adapter is enabled, logs include its trainable
parameter count, rank/scale, correction magnitude, gradient/update norms, and
L2/smoothness penalties.

When personalization EMA is enabled, the resolved decay and EMA use for
validation, checkpointing, and test evaluation are recorded in the run config
and diagnostic summary.

When a non-default late-horizon/RMSE objective is enabled, batch and epoch
logs record unweighted MAE/RMSE, weighted MAE/RMSE objective components, and
first/last horizon loss weights.

## Smoke test

From UrbanPG_few_shot_github:

~~~bash
python tests/smoke_test_personalized_ft.py
~~~

This checks tensor shapes, finite consistency loss, and gradient flow through
the frequency prompt, target node embedding, and target time embedding.
