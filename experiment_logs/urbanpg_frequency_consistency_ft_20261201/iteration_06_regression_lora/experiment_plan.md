# Iteration 06 — Rank-4 Regression LoRA

Date: 2026-12-01  
Dataset: CA-D5 few-shot (211 nodes), seed 6666  
Starting checkpoint: existing source-pretrained seed6666 checkpoint; no source pretraining  

## Motivation

The late-horizon/RMSE objective did not improve any forecast horizon over the
same-run frequency-plus-consistency control. Earlier node/horizon calibration
only learned an output-level affine correction. This iteration tests a small
zero-initialized rank-4 adapter that conditions its correction on the frozen
STCA hidden representation, while keeping the pretrained backbone and
regression head frozen.

## Runs

| Run | Frequency prompt | Pattern consistency | Regression LoRA | Rank / alpha |
|---|---:|---:|---:|---:|
| `frequency_consistency_control` | on | on | off | — |
| `regression_lora_rank4` | on | on | on | 4 / 4 |

Both runs use the same source checkpoint, CA-D5 split, seed 6666, batch size
16, Ranger learning rate 0.001, weight decay 0.0001, maximum 500 epochs,
early-stopping patience 100, and validation-MAE checkpoint selection. The LoRA
run uses correction L2 and horizon-smoothness coefficients of 0.1 each. Test
metrics are evaluated once after checkpoint selection.

## Success criteria

Paper CA-D5: MAE 12.70, RMSE 21.07, MAPE 16.41%. The goal requires test MAE
≤12.446 and test RMSE ≤20.6486. MAPE is tracked as a secondary metric.
