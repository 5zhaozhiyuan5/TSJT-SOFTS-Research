# RAMP temperature 0.05 — paper comparison

- Branch: `experiment/urbanpg-ramp-temperature-calibration-20261201`
- Dataset: CAD5 few-shot (211 nodes), 12-step history / 12-step forecast; seed 6666
- Full RAMP arm C; batch 16; best checkpoint selected by validation MAE at epoch 137; early stop at epoch 237
- Existing source-pretrained checkpoint and existing server environment were reused. No server downloads or package installation.

| Metric | Temperature 0.05 | Paper CA-D5 | Difference |
|---|---:|---:|---:|
| MAE | 12.7621 | 12.70 | +0.0621 (+0.49%, worse) |
| RMSE | 21.4717 | 21.07 | +0.4017 (+1.91%, worse) |
| MAPE | 15.4470% | 16.41% | -0.9630 percentage points |

The 2%-improvement targets are MAE <= 12.446 and RMSE <= 20.6486. This run misses both. Retrieval became more concentrated (confidence 0.1076, normalized entropy 0.8838, top-1 weight 0.4226), but the test MAE/RMSE did not reach the paper values. Sharpening retrieval alone is insufficient; the next iteration should target the residual's effect on forecast errors or improve RMSE calibration, selecting all settings by validation only.
