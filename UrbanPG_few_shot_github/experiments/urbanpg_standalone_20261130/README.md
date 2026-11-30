# Three independent REAL-ONLY UrbanPG adaptations (no ReAugment)

This branch corrects the previous interpretation: **FAF × UrbanPG, OATS-inspired × UrbanPG, SEMPO-inspired × UrbanPG**. None uses generated synthetic.pt files, and the experiments do not use one another's modules. All start from original source-pretrained UrbanPG fine tuning on *real target city TRAIN windows only*.

| Run | Inspired by | Mechanism | Changes |
|---|---|---|---|
| FAF | AISTATS 2026 *Filter, Augment, Forecast* | Use lagged EMA prompt-only reference MAE vs current prompt MAE to compute bounded [.5,1.5] weights on **real TRAIN** windows; all steps use original target labels | TRAIN loss only |
| OATS | NeurIPS 2026 *Online Data Augmentation for Time Series Foundation Models* | **Online augment REAL minibatches**, pairing nearest time-of-day records; joint convex interpolation of history-flow and future-flow; warm-up first 10 epochs then gradually anneal mixing strength (.18→0). Extra loss weight .25. No diffusion, no synthetic dataset/pool | TRAIN-only augmentation |
| SEMPO | NeurIPS 2025 *SEMPO: Lightweight Foundation Models for Time Series Forecasting* | Use TRAIN history per-node short-frequency FFT descriptors to route among 4 learnable shared prompt experts; 0.1 residual injected into node embeddings via parametrization | Node prompt representation |

**These are lightweight adaptations inspired by the papers, not exact implementations.** OATS is *not* fully reproduced: online diffusion, data-selection/generation RL are omitted. FAF is not the full AdaRho method. SEMPO is not the full EASD/MoPFormer.

## Run

From `UrbanPG_few_shot_github/`:

```bash
git switch experiment/urbanpg-standalone-faf-oats-sempo-20261130
export SRC=/home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth
bash experiments/urbanpg_standalone_20261130/run_three.sh
```

Select one only: `ARMS=FAF bash experiments/urbanpg_standalone_20261130/run_three.sh`.

All use CAD5 seed6666 by default; 16 batch, 32 optimizer steps per epoch, maximum 500, patience100, identical source-pretrained checkpoint, same real TRAIN/VAL/TEST. No `--augmented_pt`, no ReAugment generation or files. The script *explicitly rejects* an augmentation file.

Results:
- `run_manifest.json`: fixed checkpoint hash/git version/experiment names.
- `ARM/finetune/CAD5_few_shot/standalone_updates.jsonl`: FAF EMA and reweighting, OATS online mix strength and effective perturbations, SEMPO router entropy and prompt-bank norms.
- `ARM/finetune/CAD5_few_shot/epoch_metrics.jsonl`: real loss, validation MAE, gradient norm, epoch time, GPU memory.
- `ARM/finetune/CAD5_few_shot/final_summary.json`: best validation selected checkpoint's test metrics.
- `experiment_summary.csv`: all three MAE/RMSE values.

Reference: existing original UrbanPG real-only E0 test MAE **12.815503**, same CAD5 seed6666. No E0 rerun needed.

## Interpretation
- FAF tests learning priorities for scarce **real** target windows, not synthetic data management.
- OATS adds target TRAIN-derived examples on-the-fly, not ReAugment.
- SEMPO changes only prompt representation, not shared backbone. Its 12-step FFT cannot identify actual weekly periodicity; use no weekly-frequency claims.
- OATS uses additional forward passes and artificial mixed samples. Performance improvement is not guaranteed.
- Any improvement from one seed must be repeated on another seed/city before publication.

The code was submitted and is equipped with CPU preflight, but **GPU training has not been run or verified by the assistant**.
