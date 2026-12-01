# Iteration 03 — Node-by-Horizon Output Calibration

Date: 2026-12-01  
Dataset: CA-D5 few-shot, 211 nodes  
Seed: 6666  
Pretrained checkpoint SHA-256: `630a1c3a25648e3cde7c2e457c058cc9f92f266fc18c1b5b326aa2677a8e6fbe3`  
Code commit: `55911ef2f6edfc61da71a47d1d34bdd6ee9a2265`

## Results

| Run | Best epoch | Test MAE | Test RMSE | Test MAPE | MAE vs paper | RMSE vs paper | MAPE vs paper |
|---|---:|---:|---:|---:|---:|---:|---:|
| Paper CA-D5 | — | 12.70 | 21.07 | 16.41% | — | — | — |
| Calibration only | 137 | 12.7994 | 21.4996 | 15.4597% | +0.78% | +2.04% | −0.9503 pp |
| Frequency + calibration | 128 | 12.5995 | 21.2326 | 15.3686% | −0.79% | +0.77% | −1.0414 pp |
| Prior frequency + consistency | 177 | 12.5846 | 21.2248 | 15.2559% | −0.91% | +0.73% | −1.1541 pp |

The calibration-only run did not improve over the prior no-RevIN control (MAE 12.7228, RMSE 21.2971, MAPE 15.3675%). Adding the calibrator to the frequency prompt was almost identical to the earlier frequency-only run (MAE 12.5966, RMSE 21.2543, MAPE 15.3544%): MAE was 0.0030 higher, RMSE 0.0217 lower, and MAPE 0.0142 percentage points higher. It also trailed the prior frequency-plus-consistency run slightly on all three metrics.

The calibrator was active rather than inert. At the selected frequency-plus-calibration checkpoint, the mean scale was 1.0035 (range 0.8605–1.0796), mean absolute bias 0.0354, mean absolute prediction correction 0.0542, gradient norm 0.1876, and parameter update norm 0.1369. The small correction changed the outputs, but did not generalize into a measurable gain over the frequency prompt alone.

Paper values are 12.70 MAE, 21.07 RMSE, and 16.41% MAPE for CA-D5. The goal requires both test MAE ≤12.446 and test RMSE ≤20.6486. Frequency + calibration is still 0.1535 MAE and 0.5840 RMSE above those limits. MAPE remains lower than the paper, but it does not compensate for the unmet MAE/RMSE target.

## Interpretation and next iteration

The failure of fixed node-by-horizon affine calibration suggests the remaining error depends on the current traffic window, not just a persistent node/horizon offset. The next candidate is a history-conditioned residual adapter after the frozen prediction head. A shared small MLP will use causal per-node features from the 12 observed traffic points (recent level, short-term slope, acceleration, and local variability) to produce bounded per-horizon corrections. A per-node gate will personalize the correction. The adapter will start at zero correction, preserve the pretrained backbone input and prediction, and use shrinkage plus horizon smoothness. Compare adapter-only with frequency prompt + adapter on the same seed/checkpoint, using validation MAE for selection and one final test evaluation.

The design follows shift-conditioned calibration ideas in [DynaTTA (ICML 2025, PMLR)](https://openreview.net/pdf?id=a399SmgWGl), but conditions on the observed support-window features and does not use online test-time feedback. The pretrained checkpoint remains the existing source model; no pretraining or server-side download is part of this experiment.
