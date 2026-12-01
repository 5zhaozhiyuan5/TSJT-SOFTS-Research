# Iteration 05 — Late-Horizon and RMSE Objective

Date: 2026-12-01  
Dataset: CA-D5 few-shot, 211 nodes  
Seed: 6666  
Checkpoint SHA-256: `630a1c3a25648e3cde7c2e457c058cc9f92f266fc18c1b5b326aa2677a8e6fbe3`  

## Test results

Paper CA-D5 reference: MAE 12.70, RMSE 21.07, MAPE 16.41%.

| Run | Best epoch | Test MAE | MAE vs paper | Test RMSE | RMSE vs paper | Test MAPE | MAPE vs paper |
|---|---:|---:|---:|---:|---:|---:|---:|
| Same-run frequency + consistency control | 177 | 12.5846 | −0.91% better | 21.2248 | +0.73% worse | 15.2559% | −1.1541 pp |
| Late-horizon + RMSE objective | 158 | 12.6512 | −0.38% better | 21.2823 | +1.01% worse | 15.3031% | −1.1069 pp |

The candidate was worse than its same-run control by 0.0666 MAE (0.53%), 0.0576 RMSE (0.27%), and 0.0471 MAPE percentage points. It did not meet the joint target MAE ≤12.446 and RMSE ≤20.6486.

## Error-profile check

The candidate objective increased weights from 0.8 at horizon 1 to 1.2 at horizon 12 after normalization, and mixed 20% weighted RMSE with 80% weighted MAE. It did not improve the later steps: compared with control, candidate MAE/RMSE were worse at every one of the 12 horizons. Average horizons 1–6 changed from MAE/RMSE 10.82/18.42 to 10.88/18.46; horizons 7–12 changed from 14.35/23.57 to 14.43/23.64.

The same-run control exactly reproduced the earlier frequency-plus-consistency result, so the run is consistent with the previous baseline. The loss change is rejected for this target/seed. It appears to move the optimization away from the model's best ordinary-MAE solution without reducing long-horizon errors.

## Next iteration

Test a rank-4, zero-initialized low-rank adapter on the frozen final regression projection. The prior node-by-horizon affine calibrator only applied output-level scale/bias corrections; the proposed adapter instead makes the correction depend on the frozen STCA hidden representation. Keep the pretrained backbone frozen, frequency prompt and pattern consistency on, and compare a same-run control with the adapter variant using the existing source checkpoint, data split, seed, and early-stopping protocol.
