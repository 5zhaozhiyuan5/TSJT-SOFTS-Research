# Iteration 03 — Node-by-Horizon Output Calibration

## Motivation

Iteration 02 applied per-window RevIN before UrbanPG's frozen backbone. On CA-D5 few-shot seed 6666, it raised test MAE/RMSE to 15.5164/28.2448 from 12.7228/21.2971 for the prior no-RevIN control. The learned input normalization therefore changed a useful pretrained representation instead of improving it.

UrbanPG's personalized fine-tuning path freezes its regression head. This iteration adds a small trainable calibration layer after that head, so the backbone continues to receive its original globally standardized traffic input. For each node and forecast horizon:

`log_scale = 0.25 * tanh(raw_log_scale)`

`bias = 0.25 * tanh(raw_bias)`

`prediction_calibrated = exp(log_scale) * prediction + bias`

Both raw parameters start at zero, making the initial adapter exactly the identity. The training objective adds mean-square shrinkage for scale/bias and adjacent-horizon smoothness. The target support split is used for training, validation MAE selects the checkpoint, and the test set is evaluated once afterward.

This is a supervised few-shot output calibrator inspired by parameter-efficient output adaptation in DynaTTA; it does not use DynaTTA's online test-time feedback. Reference: [DynaTTA (ICML 2025, PMLR)](https://openreview.net/pdf?id=a399SmgWGl).

## Runs

| Variant | Frequency prompt | Consistency | Output calibration |
|---|---|---|---|
| `calibration_only` | disabled | disabled | enabled |
| `frequency_calibration` | enabled | disabled | enabled |

The frequency prompt is included because the previous `frequency_only` run was the best isolated component. Consistency is disabled because `consistency_only` did not improve MAE/RMSE and adding it to the full run gave little benefit.

## Fixed settings

- Dataset: CA-D5 few-shot, 211 nodes.
- Seed: 6666; batch size: 16; learning rate: 0.001; weight decay: 0.0001.
- Maximum 500 epochs, validation-MAE early stopping patience 100.
- Pretrained checkpoint: `/home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth` (SHA-256 `630a1c3a25648e3cde7c2e457c058cc9f92f266fc18c1b5b326aa2677a8e6fbe3`).
- No source pretraining, environment installation, or server download.
- Server code, outputs, and copied logs stay under `/home/zhaozhiyuan`.

## Success target

Paper CA-D5 MAE/RMSE/MAPE are 12.70/21.07/16.41%. The iterative target requires both MAE ≤ 12.446 and RMSE ≤ 20.649 (at least 2% below the paper); MAPE is tracked as a third metric.
