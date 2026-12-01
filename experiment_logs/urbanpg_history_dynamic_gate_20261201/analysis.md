# History-Conditioned Dynamic Gate — Results

Dataset: CA-D5 few-shot, 211 nodes  
Seed: 6666  
Checkpoint: existing source-pretrained seed6666 checkpoint; no pretraining  
Best epoch: 127 of 227; early stopped at epoch 227.

## Test results against the paper

| Metric | This run | UrbanPG paper, CA-D5 | Difference |
|---|---:|---:|---:|
| MAE | 12.5886 | 12.70 | 0.1114 lower (0.88%) |
| RMSE | 21.2435 | 21.07 | 0.1735 higher (0.82%) |
| MAPE | 15.2644% | 16.41% | 1.1456 percentage points lower |

The run does not meet the joint 2% target. The required thresholds are MAE
≤12.446 and RMSE ≤20.6486; this run remains 0.1426 MAE and 0.5949 RMSE above
those thresholds.

## Mechanism check

The dynamic gate was active at the selected epoch: mean gate 0.2328, gate
standard deviation 0.0577, mean absolute bounded logit offset 0.2934, and mean
absolute adapter correction 0.0332. The adapter gradient norm was 0.1187 and
its parameter update norm was 0.0471. The change was implemented and learned;
it did not produce the required test improvement.

Test errors still rise with forecast horizon: horizon-1 MAE/RMSE were
8.7507/14.5551, while horizon-12 MAE/RMSE were 15.5799/25.1623. Validation
MAE at checkpoint selection was 11.6191 versus test MAE 12.5886. This points
to a validation-to-test generalization gap; the metrics alone do not identify
its cause.

The correction penalty at the best epoch was about 0.000165 against supervised
loss about 8.5057, so simply lowering the correction L2 weight is not
supported by this run. The next distinct candidate is to condition the gate
on calendar context (time-of-day and weekday) in addition to observed traffic
history, while keeping the correction bounded and zero-initialized. This
targets recurring temporal regimes without repeating the already-tested
late-horizon loss, output calibration, regression LoRA, or EMA changes.

## Files

- Full logs archive: `artifacts/history_dynamic_gate_logs_20261201.tar.gz`
- Local extracted logs: `D:\模型日志\UrbanPG-History-Dynamic-Gate-20261201\server_archive`
- Server output remains under `/home/zhaozhiyuan/urbanpg_history_dynamic_gate_20261201/`.
