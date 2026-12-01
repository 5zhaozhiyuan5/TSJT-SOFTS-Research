# RAMP frequency retrieval — paper comparison

## Run configuration

- Branch: `experiment/urbanpg-ramp-frequency-retrieval-20261201` (source commit `81f4766`)
- Dataset: CAD5 few-shot, 211 nodes; 12-step history and 12-step forecast
- Seed 6666; batch 16; existing UrbanPG source-pretrained checkpoint; existing server environment
- Each arm selected its checkpoint by validation MAE and evaluated the test split once
- Arms: A multi-scale frequency + low-rank prompt; B retrieval + low-rank prompt; C full RAMP

## Test metrics vs UrbanPG paper CA-D5

| Arm | Best epoch / epochs | Test MAE | Paper MAE 12.70 | Test RMSE | Paper RMSE 21.07 | Test MAPE | Paper MAPE 16.41% |
|---|---:|---:|---:|---:|---:|---:|---:|
| A: multi-scale + low-rank | 137 / 237 | 12.7639 (+0.50% worse) | 12.70 | 21.4905 (+2.00% worse) | 21.07 | 15.4064% (-1.0036 pp) | 16.41% |
| B: retrieval + low-rank | 122 / 222 | 12.7636 (+0.50% worse) | 12.70 | 21.5032 (+2.06% worse) | 21.07 | 15.4264% (-0.9836 pp) | 16.41% |
| C: full RAMP | 137 / 237 | 12.7624 (+0.49% worse) | 12.70 | 21.4733 (+1.91% worse) | 21.07 | 15.4410% (-0.9690 pp) | 16.41% |

Lower MAPE is better; its differences are percentage points. The 2%-improvement targets are MAE <= 12.446 and RMSE <= 20.6486. No arm meets either target on MAE or RMSE. All three have lower MAPE than the paper value, but that does not meet the two-metric target. C is marginally best within these three arms on MAE/RMSE, with very small differences.

## Diagnostics

C's retrieval bank used only 509 target-training history windows; validation/test examples and future labels were excluded, and 12-step history overlap was masked. The selected checkpoint reports retrieval confidence 0.0084, normalized retrieval entropy 0.991, and top-1 weight 0.293. The reliability gate mean was 0.355. The run warns that retrieval confidence is very low. This suggests the top-K retrieval weights were diffuse, so retrieval was not providing a sharply selected reference. It is a diagnostic lead, not proof of the cause of the test result.

A next controlled iteration should keep the data split, seed, checkpoint, and optimizer fixed and tune retrieval temperature/confidence using validation diagnostics only. Do not select settings from test metrics.
