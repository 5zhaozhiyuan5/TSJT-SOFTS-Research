# Iteration 06 — Rank-4 Regression LoRA Results

Date: 2026-12-01  
Dataset: CA-D5 few-shot, 211 nodes  
Seed: 6666  
Pretrained checkpoint SHA-256: `630a1c3a25648e3cde7c2e457c058cc9f92f266fc18c1b5b326aa2677a8e6fbe3`  
Code commit: `5df3bd6145f29216d06a8f254308561e65738584`

## Final test metrics

Paper reference: MAE 12.70, RMSE 21.07, MAPE 16.41%. The requested 2% joint
improvement requires MAE ≤12.446 and RMSE ≤20.6486.

| Run | Best epoch | Test MAE | MAE vs paper | Test RMSE | RMSE vs paper | Test MAPE | MAPE vs paper |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frequency + consistency control | 177 | 12.5846 | 0.91% lower | 21.2248 | 0.73% higher | 15.2559% | 1.1541 pp lower |
| Frequency + consistency + rank-4 LoRA | 226 | 12.6179 | 0.65% lower | 21.2417 | 0.81% higher | 15.3087% | 1.1013 pp lower |

Relative to the same-run control, LoRA increased MAE by 0.0333 (0.265%),
increased RMSE by 0.0169 (0.080%), and increased MAPE by 0.0528 percentage
points. Neither run reaches the joint 2% target. The control reproduces the
previous frequency-plus-consistency result exactly.

## Module diagnosis

The LoRA adapter was active: its best-epoch gradient norm was 1.8004, both
adapter tensors changed, parameter delta norm was 0.0228, and mean absolute
forecast correction was 0.0665 (maximum 0.5100). It was not a no-op. Training
MAE at the selected epoch was lower than the control's (8.0648 vs 8.2196), but
validation and test MAE were both worse. This points to a small generalization
gap from the extra feature-conditioned correction.

Test MAE was worse than control at all 12 horizons. RMSE improved slightly at
horizons 7–10 but worsened at horizons 1–6 and 11–12; the gains did not offset
the losses in the overall metric. The adapter is rejected for this setting.

## Next iteration

Test exponential moving average (EMA) of the trainable personalization
parameters. The motivation is the observed train/validation gap: smoothing the
trajectory may reduce noisy target-specific updates without adding another
high-capacity correction. Keep the same pretrained checkpoint, data split,
seed, and frequency-plus-consistency method; compare EMA against the same-run
control, select checkpoints using validation data only, and evaluate test once.
