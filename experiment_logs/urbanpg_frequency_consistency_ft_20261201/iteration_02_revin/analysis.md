# Iteration 02 — Personalized RevIN

Date: 2026-12-01  
Dataset: CA-D5 few-shot, 211 nodes  
Seed: 6666  
Pretrained checkpoint: `/home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth`  
Checkpoint SHA-256: `630a1c3a25648e3cde7c2e457c058cc9f92f266fc18c1b5b326aa2677a8e6fbe3`

## Completed run

`control_revin` used the existing pretrained weights, enabled per-node reversible instance normalization, and disabled the frequency prompt and consistency loss. Early stopping selected epoch 230 (330 epochs trained). Final test metrics:

| Metric | Iteration 02 | Prior no-RevIN control | Paper CA-D5 | vs prior control | vs paper |
|---|---:|---:|---:|---:|---:|
| MAE | 15.5164 | 12.7228 | 12.70 | +21.96% | +22.18% |
| RMSE | 28.2448 | 21.2971 | 21.07 | +32.62% | +34.06% |
| MAPE | 19.2887% | 15.3675% | 16.41% | +3.9212 pp | +2.8787 pp |

This iteration is a clear regression. The normalization adapter was active: its gradient norm at the selected epoch was 0.3902 and its parameter update norm was 0.0324. Input-window standard deviation averaged 0.1196; the pretrained backbone therefore received per-window normalized traffic with a substantially different scale from its original globally standardized input. The pretrained convolution/STCA backbone is frozen during this fine-tuning path, so the prompt parameters and RevIN affine parameters could not compensate for that representation shift. The learned RevIN scale mean was 0.8103 (min 0.5078, max 1.3268), with mean absolute bias 0.1442.

## Early-stopped variant

`frequency_revin` was stopped at epoch 95 after its validation MAE remained around 14.50, far above the prior experiment's best validation MAE (about 11.70). It has no test result and must not be reported as a completed evaluation. Its partial log is retained locally for diagnosis; the remote branch will receive the completed `control_revin` logs and this report, not the incomplete variant log.

## Next iteration

Do not normalize the backbone input. Add a lightweight node-by-horizon output calibration adapter after UrbanPG's regression head:

`y'[h,n] = exp(0.25 * tanh(a[h,n])) * y[h,n] + 0.25 * tanh(b[h,n])`

Initialize `a=b=0` so the adapter begins as the identity; bound scale and bias corrections to avoid large unsupported changes. Train it only on the existing few-shot target training split, use validation early stopping, and add shrinkage plus horizon smoothness regularization to limit overfitting. Compare calibration alone and frequency prompt plus calibration, using the same pretrained checkpoint and seed 6666. Report MAE, RMSE, and MAPE against the paper and prior frequency-only result.

This follows the parameter-efficient output-calibration direction used with frozen forecasting backbones in DynaTTA, while using supervised few-shot support data instead of DynaTTA's online test-time feedback setting: [DynaTTA, ICML 2025 / PMLR](https://openreview.net/pdf?id=a399SmgWGl).
