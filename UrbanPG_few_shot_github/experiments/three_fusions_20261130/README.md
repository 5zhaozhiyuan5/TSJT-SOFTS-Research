# UrbanPG × ReAugment: 3 **independent** paper-inspired fusion experiments

Each experiment starts from the same original UrbanPG + ReAugment E1 generated pool. **No stacking and no reruns of E0/E1.** The common pool, source-pretrained checkpoint, real TRAIN/VAL/TEST splits, seed 6666, 25% synthetic draws, 0.25 synthetic loss weight, batch16, 32 steps per epoch, maximum500 epochs and patience100 are kept constant.

| Arm | Source paper | UrbanPG adaptation | Code change |
| --- | --- | --- | --- |
| FAF | AISTATS 2026 *Filter, Augment, Forecast* | EMA prompt reference computes bounded relative per-real-window MAE weights; real windows reweighted dynamically; synthetic sampling unchanged | loss in `trainer.train` |
| OATS | NeurIPS 2026 *Online Data Augmentation for Time Series Foundation Models* | Every 10 epochs re-score original ReAugment synthetic pool using current UrbanPG and last REAL TRAIN MAE; sample moderately difficult windows with 20% uniform exploration; static pool is **not** online diffusion generation | `FixedMixBatchSampler` |
| SEMPO | NeurIPS 2025 *SEMPO: Lightweight Foundation Models for Time Series Forecasting* | TRAIN-history low/mid/high spectral energies condition 4 shared prompt experts; learn a frequency-routed residual added to node prompt; original node embeddings and frozen source backbone preserved | node embedding parametrization |

These are **lightweight adaptations**, not exact paper reproductions. In particular, FAF's complete AdaRho filtering/augmentation pipeline, OATS's online diffusion generator, and SEMPO's EASD/MoPFormer are NOT implemented verbatim. Never claim a direct reproduction or guaranteed novelty.

## Mechanisms and information flow

**FAF:** during UrbanPG fine-tune, calculate per-REAL-window current MAE and lagged EMA reference MAE on that same real TRAIN minibatch. Normalize the difference using robust batch statistics, clip weights to [.5,1.5], and use masked weighted MAE for real windows. Update the EMA only on learned prompt parameters every optimizer step. Keep the synthetic component unchanged. Does not use val/test labels for weights. *Hypothesis:* prioritizing still learnable genuine target windows reduces synthetic-induced bias.

**OATS:** preserve 25% synthetic per epoch, while choosing *which* generated windows to draw. Initially sample uniformly; every 10 epochs calculate synthetic pool loss with current UrbanPG, target moderate difficulty near the preceding epoch's genuine TRAIN MAE + robust spread, mix an exploration floor 20%. This is online selection from an existing pool, not online generation. *Hypothesis:* generated examples have changing utility for personalized prompts.

**SEMPO:** on up to 512 evenly spaced real TRAIN history windows (12 steps), compute per-node log averaged FFT band energies and normalize across nodes. Learn a 4-entry shared prompt bank and a 3-to-4 router. Inject `0.1 * (softmax(node_energy @ router) @ bank)` as residual to trainable `node_emb` through PyTorch parametrization. The rest of UrbanPG forward and pretrained shared network remain unchanged. *Hypothesis:* sharing frequency-conditioned prompt basis regularizes few-shot node adaptation.

## Reproduction

From `UrbanPG_few_shot_github/` on the GPU server:

```bash
git switch experiment/urbanpg-faf-oats-sempo-independent-20261130
export SRC=/home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth
export OLDROOT=experiments/reaugment_promptgain_20261130/outputs/CAD5_few_shot/seed6666
bash experiments/three_fusions_20261130/run_three.sh
```

Defaults to `ARMS="FAF OATS SEMPO"`. To run one only: `ARMS=FAF bash experiments/three_fusions_20261130/run_three.sh`. To point to a different existing artifact `export SYNTHETIC=/absolute/path/to/E1/synthetic.pt`. All use the same selected source synthetic file.

Log files:
- `run_manifest.json`: source and synthetic file SHA256, Git commit, environment.
- `FAF/finetune/CAD5_few_shot/fusion_updates.jsonl`: reference online/EMA MAE difference, weight range, EMA steps.
- `OATS/.../fusion_updates.jsonl`: periodic sampling distribution entropy, effective pool size, sample scores, exploration.
- `SEMPO/.../fusion_updates.jsonl`: shared bank norm, routing entropy and expert activation mean.
- `*/finetune/CAD5_few_shot/epoch_metrics.jsonl`: val MAE, separate real/synthetic train MAE, exact numbers of sampled windows, gradient norm, GPU peak, times.
- `*/finetune/CAD5_few_shot/final_summary.json`: test metrics for validation-chosen best epoch.
- `experiment_summary.csv`: all three results.

Existing reference: **original UrbanPG real only E0 test MAE 12.815503**, augmented E1 test MAE **12.876316**, both on CAD5 seed6666. Improve first based on validation MAE; avoid selecting hyperparameters from test data. Any promising result should be repeated on another seed and city.

## Important caveats

- Train time FFT from length 12 only captures *short-term fluctuation*, not weekly traffic periodicity. No unsupported 'weekly spectral pattern' claims.
- OATS's online pool scoring costs extra forward passes every 10 epochs.
- FAF EMA reference duplicates model weights: GPU memory overhead expected, and relative loss is a heuristic, not original AdaRho's full theoretical method.
- Structural SEMPO comparison uses the same pretrained backbone, but introduces extra learnable prompt basis/router parameters (report them).
- This branch contains code and CPU selfcheck. **No model training has been run by the assistant.**
