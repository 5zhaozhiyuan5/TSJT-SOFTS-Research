# Iteration 04 — History-Conditioned Residual Adapter

Date: 2026-12-01  
Dataset: CA-D5 few-shot, 211 nodes  
Seed: 6666  
Checkpoint: existing source-pretrained seed6666 checkpoint (SHA-256 `630a1c3a25648e3cde7c2e457c058cc9f92f266fc18c1b5b326aa2677a8e6fbe3`)  

## Test results

Paper reference for CA-D5: MAE 12.70, RMSE 21.07, MAPE 16.41%.

| Run | Best epoch | Test MAE | MAE vs paper | Test RMSE | RMSE vs paper | Test MAPE | MAPE vs paper |
|---|---:|---:|---:|---:|---:|---:|---:|
| History adapter only | 137 | 12.7671 | +0.53% worse | 21.4345 | +1.73% worse | 15.4345% | −0.9755 pp |
| Frequency + history adapter | 141 | 12.5832 | −0.92% better | 21.2131 | +0.68% worse | 15.3093% | −1.1007 pp |

Neither run reaches the target of at least 2% improvement on both MAE and RMSE. That requires MAE ≤12.446 and RMSE ≤20.6486.

## Interpretation

The history adapter is active: at the selected frequency-plus-history checkpoint its mean absolute correction was 0.0249, gradient norm 0.1068, and parameter update norm 0.0435. Yet adding it to the frequency prompt produced almost the same test scores as the earlier frequency-plus-consistency run (12.5846 / 21.2248 / 15.2559). MAE changed by −0.0014 and RMSE by −0.0117, while MAPE worsened by 0.0534 percentage points. These are negligible single-seed differences, so the new adapter has not shown a useful gain.

The history-only variant was worse than the no-RevIN control (12.7228 / 21.2971 / 15.3675) on all three test metrics. Both variants had much better validation than test metrics, so validation MAE alone is not a reliable predictor of the CA-D5 test result here.

## Next iteration

Test a targeted support-window augmentation/reweighting module inspired by ReAugment: identify overfit-prone target windows using prediction disagreement from a small local model zoo, then apply conservative, trend-preserving transforms only to those windows during the existing personalized fine-tuning. Reuse the existing pretrained checkpoint and environment; do not add a separate pretraining stage. Keep augmentation gated off for low-disagreement windows, log selected-window coverage and transform magnitudes, and compare against a same-run control and the current frequency-plus-consistency best.
