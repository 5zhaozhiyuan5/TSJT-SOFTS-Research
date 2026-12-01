# Target Calendar Prototype Initialization

Date: 2026-12-01  
Dataset: CA-D5 few-shot (211 nodes), seed 6666  
Source checkpoint: existing source-pretrained seed6666 checkpoint; no pretraining  
Run count: one new candidate only; the historical control is reused for comparison.

## Motivation

The target model currently creates its day-of-slot and weekday embedding tables
with fresh Xavier initialization, while the existing source checkpoint contains
five learned day/week tables (`t_emb1` through `t_emb5`). This run initializes
the target tables to the arithmetic mean of those five source tables before
few-shot fine-tuning. The target tables remain trainable. All other settings
stay at the established frequency-prompt plus pattern-consistency control.

This isolates calendar-table transfer as the only change. It uses no target
validation or test values for initialization and reuses the existing pretrained
checkpoint and historical control; it does not retrain either one.

## Run

One CA-D5 seed6666 run, batch size 16, same source checkpoint, same data split,
same optimizer and early stopping as the existing control. Test metrics are
computed once after validation-MAE checkpoint selection.

| Run | Frequency prompt | Pattern consistency | Source calendar prototype |
|---|---:|---:|---:|
| Historical `frequency_consistency_control` | on | on | off (random target init) |
| `calendar_source_prototype_init` | on | on | mean of source tables 1–5 |

Paper CA-D5: MAE 12.70, RMSE 21.07, MAPE 16.41%. The joint 2% targets are MAE
≤12.446 and RMSE ≤20.6486. MAPE is tracked as a secondary metric.
