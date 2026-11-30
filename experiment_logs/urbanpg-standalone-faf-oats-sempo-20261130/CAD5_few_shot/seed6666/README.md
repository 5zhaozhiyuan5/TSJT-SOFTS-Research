# UrbanPG Standalone FAF / OATS / SEMPO

- Branch: experiment/urbanpg-standalone-faf-oats-sempo-20261130
- Experiment code commit: 06c0c4ceaf7f10114c3d262f6011c3618d7f2cdd
- Dataset: CAD5_few_shot (211 nodes), seed 6666
- Initialization: reused the existing source-pretrained UrbanPG checkpoint at /home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth; SHA256 630a1c3a25648e3cde7c2e457c058cc9f92f266fc18c1b5b326aa2677a8e6fbe3
- Ran FAF, OATS, and SEMPO sequentially in the existing urbanpg_env; no source pretraining, ReAugment generation, synthetic windows, server downloads, or environment installation.
- Training settings: batch 16, 32 optimizer steps per epoch, max 500 epochs, patience 100, seed 6666.
- These are paper-inspired UrbanPG adaptations, not canonical reproductions of the cited methods.
- FAF/OATS/SEMPO diagnostics report all mechanisms active and no warnings.
- Training logs, step/epoch diagnostics, audits, horizon metrics, summaries, and runner provenance are saved under CAD5_few_shot/seed6666/{FAF,OATS,SEMPO}. Model checkpoint tensors are excluded from the log archive.

## Paper comparison: CA-D5 few-shot

UrbanPG paper Table 2 reports CA-D5 MAE 12.70, RMSE 21.07, and MAPE 16.41%; its reported results average five runs over 12 forecast horizons. This experiment is one run (seed 6666), so this is a single-seed reference comparison. Source: https://ojs.aaai.org/index.php/AAAI/article/download/38554/42516

| Variant | MAE (ours vs paper) | RMSE (ours vs paper) | MAPE (ours vs paper) |
|---|---:|---:|---:|
| FAF | 12.8166 (+0.1166, +0.92%) | 21.2593 (+0.1893, +0.90%) | 15.5689% (−0.8411 pp) |
| OATS | 12.7906 (+0.0906, +0.71%) | 21.2188 (+0.1488, +0.71%) | 15.4492% (−0.9608 pp) |
| SEMPO | 12.8195 (+0.1195, +0.94%) | 21.2567 (+0.1867, +0.89%) | 15.4392% (−0.9708 pp) |
| UrbanPG paper, CA-D5 | 12.70 | 21.07 | 16.41% |

MAE and RMSE remain slightly above the paper values in this single-seed run; MAPE is below the paper value. Lower is better for all three metrics.

Best-validation epochs: FAF 168, OATS 169, SEMPO 168. The branch analyzer reports zero warnings for all three runs.
