# Full-V2 Dynamic Consistency — CA-D5 Results

Date: 2026-12-01  
Branch: `experiment/urbanpg-fullv2-dynamic-consistency-20261201`  
Code commit used for training: `fd11422045ebc5ed4a2632339056431418c8d1c4`  
Dataset: CA-D5 few-shot (`CAD5_few_shot`, 211 nodes), seed 6666, batch size 16.  
Source checkpoint: existing seed6666 checkpoint, SHA-256
`630a1c3a25648e3cde7c2e457c058cc9f92f266fc18c1b5b326aa2677a8e6fbe3`.

## Final results

Paper reference for CA-D5: MAE 12.70, RMSE 21.07, MAPE 16.41%. The joint 2%
improvement thresholds are MAE ≤12.446 and RMSE ≤20.6486.

| Run | Best epoch | Validation MAE | Test MAE | MAE vs paper | Test RMSE | RMSE vs paper | Test MAPE | MAPE vs paper |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical Frequency Only | 128 | 11.626674 | 12.596558 | 0.81% lower | 21.254320 | 0.87% higher | 15.3544% | 1.0556 pp lower |
| Historical Full (frequency + consistency) | 177 | 11.638477 | 12.584591 | 0.91% lower | 21.224785 | 0.73% higher | 15.2559% | 1.1541 pp lower |
| Full-V2 dynamic consistency | 119 | 11.819286 | 12.757027 | 0.45% higher | 21.500570 | 2.04% higher | 15.4203% | 0.9897 pp lower |

Full-V2 missed the 2% thresholds by 0.311027 MAE and 0.851970 RMSE. Against
the historical Full run, it was worse by 0.172436 MAE (1.37%), 0.275785 RMSE
(1.30%), and 0.1644 MAPE percentage points. Against Frequency Only, validation
MAE was worse by 0.192613 and test MAE was worse by 0.160469. The branch's
documented gate for paired seeds 2026 and 1 therefore fails; those seeds were
not started.

The run early-stopped at epoch 219 after selecting epoch 119. It used the
existing pretrained checkpoint and environment; no source pretraining or
server downloads/installs occurred. Test was evaluated once.

## Diagnostic and interpretation

The train-only diagnostic saw 76,297 valid patterns, deterministically
sampled 2,048, and calculated the P95 threshold from 2,096,128 pairs:
`0.5558832884`. The target Full checkpoint loaded with no missing or
unexpected keys. Mean positive-view cosine was 0.997307 for the full prompt
and 0.997214 for the dynamic prompt; the node-prompt-to-dynamic-context RMS
ratio was 0.1401. Thus removing the node prompt barely changed positive-view
cosine in this diagnostic. Training later excluded about 5.5% of candidate
negative pairs at the selected threshold.

The combined Full-V2 run did not improve validation or test MAE over the
historical Frequency Only result. Because Full-V2 also introduces independent
random streams, this single-seed comparison is a screening result rather than
a perfectly paired causal estimate. The dynamic representation and empirical
P95 filtering are rejected as a performance win for this screening run; do
not rerun the four historical arms or the failed paired-seed gate.

The first launch attempt omitted `--num_nodes 211`, hit the trainer's
170-node default, and stopped during shape validation before training (zero
epochs). Its console and launcher logs are retained under
`startup_failures/attempt_01_num_nodes_default_170/`. The corrected launch
passed explicit CA-D5 dimensions and completed normally; the failed startup is
not counted as a model run.

## Next research direction

The personalization trainer initializes the target calendar embedding
randomly even though the loaded pretrained model contains five learned,
same-shaped time-of-day/weekday embedding tables. A distinct next candidate
is to initialize the target calendar table from their shared mean, then train
it normally with the already established frequency + consistency setup. This
transfers calendar structure without assuming a source-to-target node map and
has not been run in the inspected experiment logs. Reuse the existing Full
control result rather than rerunning it.
