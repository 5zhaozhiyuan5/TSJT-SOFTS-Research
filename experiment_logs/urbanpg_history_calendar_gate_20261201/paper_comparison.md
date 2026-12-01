# History Calendar Gate — paper comparison

Dataset/split: CAD5 few-shot, 12-step input and 12-step forecast; seed 6666. Test set was evaluated once after selecting the checkpoint by validation MAE.

| Metric | This run | UrbanPG paper CA-D5 | Difference | Relative change |
|---|---:|---:|---:|---:|
| MAE | 12.5563 | 12.70 | -0.1437 | 1.13% lower |
| RMSE | 21.1269 | 21.07 | +0.0569 | 0.27% higher |
| MAPE | 15.3602% | 16.41% | -1.0498 pp | 6.40% lower |

The two-percent targets are MAE <= 12.446 and RMSE <= 20.6486. This run misses both thresholds: MAE improves modestly, while RMSE is slightly worse than the paper reference.

Best checkpoint: epoch 158 by validation MAE 11.5893. Early stopping completed at epoch 258. The saved diagnostics show the history adapter was active (mean gate 0.2343; mean absolute correction 0.0338; gradient norm 0.1290), but the test metrics do not meet the target.
