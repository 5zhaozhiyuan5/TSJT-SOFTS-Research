# Iteration 07 — EMA for Personalized Fine-Tuning

Date: 2026-12-01  
Dataset: CA-D5 few-shot (211 nodes), seed 6666  
Starting checkpoint: existing source-pretrained seed6666 checkpoint; no source pretraining  

## Motivation

The rank-4 regression adapter reduced training MAE but did not improve
validation or test metrics, and its test MAE was worse than the same-run
control at every horizon. The next experiment tests whether averaging the
trainable personalized parameters over optimizer steps reduces noisy
target-specific updates without adding another learned correction.

## Runs

| Run | Frequency prompt | Pattern consistency | Personalization EMA | Status |
|---|---:|---:|---:|---|
| `frequency_consistency_control` | on | on | off | Reuse completed iteration 06 result; do not rerun |
| `frequency_consistency_ema099` | on | on | decay 0.99 | New candidate to run |

EMA tracks the trainable target node/time embeddings, RPR shared embedding,
and frequency prompt after each optimizer step. The frozen backbone remains
unchanged. The EMA weights are evaluated on validation data and used for
validation-MAE checkpoint selection; the test set is evaluated once after
selection. The EMA candidate uses the same source checkpoint, split, seed,
batch size 16, optimizer, and early-stopping patience 100 as the reused
iteration 06 control.

## Success criteria

Paper CA-D5: MAE 12.70, RMSE 21.07, MAPE 16.41%. The goal requires test MAE
≤12.446 and test RMSE ≤20.6486. MAPE is tracked as a secondary metric.
