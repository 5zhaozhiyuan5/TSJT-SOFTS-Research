# History-Conditioned Dynamic Gate

Date: 2026-12-01  
Dataset: CA-D5 few-shot (211 nodes), seed 6666  
Starting weights: existing source-pretrained seed6666 checkpoint  
Training runs: one new candidate; do not rerun the previous best.

## Rationale

The best history-adapter run uses one learned gate per node, regardless of the
current traffic window or forecast horizon. At its best epoch the gate mean was
0.188, the correction mean absolute value was 0.0249, and the correction
decreased slightly late in training. The forecast MAE also rose from 8.75 at
horizon 1 to 15.54 at horizon 12. This candidate lets the gate respond to the
five causal history features and each forecast horizon, while retaining the
existing bounded residual adapter.

The dynamic gate is initialized to zero, so its initial behavior matches the
existing node gate. Each learned logit offset is bounded to ±0.5. This is the
only model change. Frequency prompt and history adapter stay enabled;
consistency, RevIN, output calibration, regression LoRA, and EMA stay disabled.

## Protocol

- Reuse the seed6666 source-pretrained checkpoint and existing CA-D5 split.
- Keep batch size 16, learning rate 0.001, weight decay 0.0001, maximum 500
  epochs, validation-MAE early stopping patience 100.
- Select the checkpoint on validation MAE; evaluate test once afterward.
- Reuse the previously completed history-adapter run for context. Do not rerun
  controls or other seeds.

Paper CA-D5: MAE 12.70, RMSE 21.07, MAPE 16.41%. The joint 2% thresholds are
MAE ≤12.446 and RMSE ≤20.6486.
