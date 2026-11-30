# UrbanPG ReAugment H1/H2: Prompt Model Zoo adaptation

This experiment **replaces the ordinary iTransformer model-zoo forecasts with prompt-only fine-tuned UrbanPG models**, while keeping the original VMAE generation and GRPO prior update routines unchanged.

**H1:** UrbanPG prompt Model Zoo with the **original ReAugment GRPO reward**:

`reward = sigmoid(eta * var(prompt_model_sample_MSE) / (generated-vs-anchor reconstruction_MSE + eps))`

**H2:** same prompt Model Zoo and anchor selection, with a bounded, *per-sample* task-aware reward:

`reward = H1_reward + 0.15 * exp(-0.5*((mean_model_MSE-q75_train)/IQR_train)^2) - 0.05 * reconstruction_MSE/(reconstruction_MSE+var_train)`.

These are **candidate method changes**, not claims of demonstrated improvement.

Both H1/H2:
- Initialize 3 UrbanPG target prompt models from the exact same source-pretrained UrbanPG backbone; shared conv/ST/regression layers frozen, target-specific prompt parameters trainable.
- Train each model for 5 epochs on two **contiguous** target-TRAIN folds (not random kfold). All real TRAIN support windows are never touched by target validation/test leakage.
- Select ReAugment anchors via **variance across the 3 prompt model per-sample MSEs**: preserve the upstream selection rule, changing only the evaluator.
- Use identical VMAE 10 epochs, GRPO 5 epochs, group size 4, final sampling temperature 1.0 and generated sample count.
- Keep the UrbanPG fine-tune protocol: CAD5 seed6666, batch16, 32 updates/epoch, patience100, 25% synthetic sampling and 0.25 synthetic loss weight.

The same REAL target TRAIN support is used for H2 calibration (75th-percentile prompt-zoo MSE, IQR and historical variance). No embargoed TRAIN query, target validation or test information enters model training/reward calibration.

### Run
Execute from `UrbanPG_few_shot_github` on the original GPU server:

```bash
export SRC=/home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth
bash experiments/reaugment_prompt_zoo_20261130/run_h1_h2.sh
```

The script defaults to `ARMS="H1 H2"`. To run only H1 first: `ARMS=H1 bash experiments/reaugment_prompt_zoo_20261130/run_h1_h2.sh`. The summary collection tolerates an unrun arm.

### Logs
- `run_manifest.json`: checkpoint SHA256, environment, git commit, seed.
- `H*/prompt_zoo.json`: per-fold prompt-model TRAIN/heldout MSE, count and optimization time.
- `H*/anchor_diagnostics.json`: selected anchor-error variance distribution.
- `H*/reward_calibration.json`: source TRAIN-only difficulty/fidelity calibration.
- `H*/rewards.jsonl`: per GRPO candidate-group call, mean and variance of original/modified reward, difficulty, reconstruction penalty.
- `H*/grpo_updates.jsonl`: advantages, prior gradient norm, step-level loss, group variance and peak GPU allocation.
- `H*/vmae_updates.jsonl`: reconstruction, KL, gradients.
- `H*/generation_diagnostics.json` and `audit.json`: synthetic distribution.
- `H*/finetune/CAD5_few_shot/epoch_metrics.jsonl`: real/synthetic loss, validation, steps, GPU allocation and time.
- `H*/finetune/CAD5_few_shot/final_summary.json` and `test.csv`: final evaluation.
- `experiment_summary.csv`: H1/H2 summary.

**Interpretation:** H1 vs historical E1 tests whether task-specific model-zoo evaluation helps. H2 vs H1 isolates reward change. Compare with historical real-only UrbanPG E0 MAE 12.815503, but don't adapt hyperparameters using test results. If promising, repeat across seeds and target cities.

**Source checkpoint path must exist on GPU server.** No GPU run is possible from this code commit; test outputs do not exist yet.

### Caution
The Model Zoo score uses all 3 models for anchor/reward. A given support window can be in-fold for two models and held out for one; the diagnostic includes held-out MSE separately. This is the baseline analogue of ReAugment's ensemble, not a purely out-of-fold anchor metric. Do not claim otherwise.
