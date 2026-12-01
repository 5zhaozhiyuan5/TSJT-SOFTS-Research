# Iteration 05 — Late-Horizon and RMSE Objective

Date: 2026-12-01  
Dataset: CA-D5 few-shot (211 nodes), seed 6666  
Starting checkpoint: existing source-pretrained seed6666 checkpoint; no source pretraining  
Code commit: `20e10b52564a24a4fbb586fb002811fc8c5d7242` (`feat(urbanpg): add horizon-aware RMSE fine-tuning loss`)

## Motivation

On the current best frequency-plus-consistency run, test MAE rises from 8.75 at horizon 1 to 15.54 at horizon 12, and RMSE rises from 14.57 to 25.07. The frequency-plus-history run has almost the same horizon profile. The next ablation therefore changes only the supervised fine-tuning objective: mildly increase weight on later horizons and include a masked RMSE term to emphasize large residuals.

This experiment does not add synthetic data, change the pretrained backbone, or use test metrics for checkpoint selection. The checkpoint remains selected by validation MAE; reported validation/test metrics remain the ordinary unweighted metrics.

## Runs

| Run | Frequency prompt | Pattern consistency | Late-horizon boost | RMSE loss weight |
|---|---:|---:|---:|---:|
| `horizon_control` | on | on | 0.0 | 0.0 |
| `late_horizon_rmse` | on | on | 0.5 | 0.2 |

A boost of 0.5 yields normalized step weights from 0.8 at horizon 1 to 1.2 at horizon 12. The candidate mixes 80% weighted MAE and 20% weighted RMSE. Both runs use the same existing pretrained checkpoint, data split, seed, batch size 16, optimizer settings, and early-stopping patience 100.

## Success criteria

Paper CA-D5: MAE 12.70, RMSE 21.07, MAPE 16.41%. The goal requires test MAE ≤12.446 and test RMSE ≤20.6486. MAPE is tracked but is not a substitute for either primary threshold.

