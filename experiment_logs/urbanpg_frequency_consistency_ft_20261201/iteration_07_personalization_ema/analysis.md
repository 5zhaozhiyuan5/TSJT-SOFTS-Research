# Iteration 07 — Personalization EMA Results

Date: 2026-12-01  
Dataset: CA-D5 few-shot (`CAD5_few_shot`), 211 nodes  
Seed: 6666; batch size: 16  
Pretrained checkpoint: existing source-pretrained seed6666 checkpoint; SHA-256
`630a1c3a25648e3cde7c2e457c058cc9f92f266fc18c1b5b326aa2677a8e6fbe3`  
Candidate started: 17:53:27 +08:00; early-stopped at epoch 279; best epoch 179.

## Final test results

Paper CA-D5 reference: MAE 12.70, RMSE 21.07, MAPE 16.41%. A joint 2%
improvement requires MAE ≤12.446 and RMSE ≤20.6486.

| Run | Test MAE | MAE vs paper | Test RMSE | RMSE vs paper | Test MAPE | MAPE vs paper |
|---|---:|---:|---:|---:|---:|---:|
| Reused frequency + consistency control (iteration 06) | 12.584591 | 0.91% lower | 21.224785 | 0.73% higher | 15.2559% | 1.1541 pp lower |
| Frequency + consistency + EMA(0.99) | 12.593307 | 0.84% lower | 21.237087 | 0.79% higher | 15.2932% | 1.1168 pp lower |

EMA versus the reused control changed MAE by +0.008717 (+0.069%), RMSE by
+0.012302 (+0.058%), and MAPE by +0.0373 percentage points. All three moved
slightly in the wrong direction. Against the paper, EMA is 0.147307 MAE above
the required threshold and 0.588487 RMSE above its threshold. MAPE is better
than the paper, but the joint MAE/RMSE target is not met.

EMA best validation MAE was 11.643663 at epoch 179; final test evaluation used
that selected checkpoint once. The run completed 279 epochs under patience
100. The frozen backbone and the existing pretrained checkpoint were reused;
there were no server downloads or installs.

## Diagnosis

The exact control result was already available from iteration 06 and was
reused. A duplicate control process was accidentally started, then stopped at
epoch 257 before final evaluation. It is marked as an incomplete attempt and
is not included as a result.

EMA applies decay 0.99 to all trainable personalization parameters at every
optimizer step: target node/time embeddings, the RPR shared embedding, and the
frequency prompt. A horizon-by-horizon comparison with the reused control
shows slightly higher MAE, RMSE, and MAPE at each of the 12 steps. This
consistent direction suggests that the long EMA window did not reduce the
generalization gap; the small magnitude means it is a near-tie, not evidence
of a large regression. EMA(0.99) is rejected for this setting.

Previously completed CA-D5 trials in the local experiment archives also
cover output calibration, history residuals, late-horizon/RMSE weighting,
rank-4 regression LoRA, ReAugment E0–E3, ReAugment H1/H2, FAF, OATS, SEMPO,
and clock-fix/J1 variants. They are not rerun here. None of the inspected
reports meets both paper-relative 2% thresholds.

## Next iteration

Test a new transfer initialization: initialize the target model's trainable
calendar embedding tables from the mean of the five same-shaped temporal
embedding tables in the existing pretrained UrbanPG checkpoint, then fine-
tune them normally with frequency prompt and pattern consistency enabled.
The fine-tuning constructor currently creates fresh random target calendar
tables even though the loaded source checkpoint contains learned time-of-day
and weekday tables. Their shapes and calendar indexing match. A shared mean
prototype is a low-capacity way to transfer calendar structure without
assuming a one-to-one source/target city mapping.

Run only this new candidate. Reuse the deterministic iteration 06 control
(MAE 12.584591 / RMSE 21.224785 / MAPE 15.2559%) rather than launching another
control. Keep the same checkpoint, CA-D5 split, seed, batch size, optimizer,
and validation-MAE checkpoint selection; evaluate test once. Record source
table norms, target initialization norms, and parameter updates to verify the
initialization path is active.
