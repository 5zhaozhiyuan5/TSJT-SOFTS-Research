# Calendar-Conditioned History Gate

Date: 2026-12-01  
Dataset: CA-D5 few-shot (211 nodes), seed 6666  
Starting weights: existing source-pretrained seed6666 checkpoint  
Training runs: one new candidate; no control rerun.

## Rationale

The recent history-conditioned dynamic gate learned per-window/per-horizon
variation, but it receives traffic-history features only. The dynamic gate was
active and the test error still increased with forecast horizon. This candidate
adds calendar context to the gate: cyclic sine/cosine encodings of the final
input time-of-day and weekday. The forecast residual branch continues to use
the same five causal traffic-history features. Thus the new information only
decides when to apply that residual correction.

The calendar contribution to the gate is zero-initialized, and the gate logit
offset remains bounded to ±0.5. All other model and training settings match
the previous history dynamic-gate run.

## Protocol

- Reuse the existing seed6666 source checkpoint and CA-D5 split.
- Batch size 16; learning rate 0.001; weight decay 0.0001; maximum 500 epochs;
  validation-MAE early stopping patience 100.
- Keep frequency prompt and history adapter enabled; keep consistency, RevIN,
  output calibration, regression LoRA, and EMA disabled.
- Select the checkpoint on validation MAE and evaluate test once afterward.
- Do not rerun any existing control or seed.

Paper CA-D5: MAE 12.70, RMSE 21.07, MAPE 16.41%. The joint 2% thresholds are
MAE ≤12.446 and RMSE ≤20.6486.
