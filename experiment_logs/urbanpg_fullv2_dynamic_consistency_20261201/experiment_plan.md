# UrbanPG Full-V2 Dynamic Consistency — CA-D5

Branch: `experiment/urbanpg-fullv2-dynamic-consistency-20261201`  
Branch code commit: `fd11422045ebc5ed4a2632339056431418c8d1c4`  
Dataset: `CAD5_few_shot` (CA-D5, 211 nodes); seed 6666; batch size 16.  
Pretrained source checkpoint: existing seed6666 checkpoint, reused as-is. No
pretraining, server downloads, or environment installation.

## Scope

Run the branch's train-only Full-V2 pattern-similarity diagnostic, then exactly
one Full-V2 training run with dynamic-prompt consistency and independent RNG
streams. Keep frequency prompting, consistency weight, optimizer, batch size,
and early stopping at the branch defaults. Use the P95 similarity threshold
measured from target training windows only.

The diagnostic may inspect the completed Full checkpoint from iteration 06
for prompt-representation comparisons. It must not retrain that checkpoint.
The historical Control, Frequency Only, Consistency Only, and Full results are
reused for comparison; no historical arm is rerun.

## Prior comparison and decision rule

Paper CA-D5: MAE 12.70, RMSE 21.07, MAPE 16.41%. The 2% joint target is MAE
≤12.446 and RMSE ≤20.6486. The archived historical full frequency-plus-
consistency result is MAE 12.5846, RMSE 21.2248, MAPE 15.2559%.

This is a single-seed screening run. The branch README says paired seeds 2026
and 1 are considered only if Full-V2 improves both validation and test MAE
over the historical Frequency Only arm. Do not start those extra runs unless
that condition is verified.

## Logging

Server root: `/home/zhaozhiyuan/urbanpg_fullv2_dynamic_consistency_20261201`  
Local logs: `D:\模型日志\UrbanPG-FullV2-Dynamic-Consistency-20261201`  
Store the diagnostic JSON/CSV, console and detailed training logs, resolved
configuration, summary, per-horizon metrics, and code/checkpoint hashes. Keep
model weights under the server's `/home/zhaozhiyuan` tree.
