# Iteration 04 — History-Conditioned Residual Adapter

## Motivation

Iteration 03 showed that a fixed node-by-horizon affine correction is active but does not improve test MAE/RMSE over the frequency prompt. This suggests that useful correction depends on the current traffic window rather than only on a persistent node/horizon offset.

Add a lightweight residual adapter after the frozen prediction head. For each node, it summarizes only the observed 12-step traffic history using the last value, recent four-step mean, recent slope, change in slope, and full-window standard deviation. A shared MLP maps these five causal features to one correction per forecast horizon. A learned per-node sigmoid gate personalizes that correction:

`correction[b,h,n] = 0.25 * tanh(MLP(history_features[b,n])[h]) * sigmoid(node_gate[n])`

The final MLP layer is zero-initialized, so the initial correction is exactly zero. The correction is regularized by its magnitude and adjacent-horizon smoothness. The pretrained UrbanPG backbone still receives the original input distribution and remains frozen. The design takes inspiration from shift-conditioned calibration in [DynaTTA (ICML 2025, PMLR)](https://openreview.net/pdf?id=a399SmgWGl), but uses supervised few-shot training and observed history features without online test feedback.

## Runs

| Variant | Frequency prompt | Consistency | Output calibration | History adapter |
|---|---|---|---|---|
| `history_adapter_only` | disabled | disabled | disabled | enabled |
| `frequency_history_adapter` | enabled | disabled | disabled | enabled |

The frequency combination tests whether this adapter adds value to the best previous component. The consistency loss and fixed output calibrator are excluded because their previous ablations did not produce a useful gain.

## Fixed settings

- Dataset: CA-D5 few-shot, 211 nodes.
- Seed: 6666; batch size: 16; learning rate: 0.001; weight decay: 0.0001.
- Maximum 500 epochs, validation-MAE early stopping patience 100.
- Reuse source checkpoint SHA-256 `630a1c3a25648e3cde7c2e457c058cc9f92f266fc18c1b5b326aa2677a8e6fbe3`.
- No source pretraining, environment installation, or server downloads.
- All server code and outputs remain under `/home/zhaozhiyuan`.

## Success target

Paper CA-D5 MAE/RMSE/MAPE: 12.70/21.07/16.41%. Require both test MAE ≤12.446 and test RMSE ≤20.6486; track MAPE as a third metric.
