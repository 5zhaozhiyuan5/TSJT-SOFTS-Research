# G1 / G2: Direct ReAugment improvement experiments

**Goal:** improve UrbanPG CAD5 few-shot accuracy by changing ReAugment synthetic *future labels* to respect real TRAIN historical→future evolution. This is an **improvement experiment**, not a diagnostic-only run.

No new large network and no VMAE/GRPO retraining. Reuses prior E1 synthetic.pt and the unchanged UrbanPG source checkpoint. No rerun E0/E1/E2/F1/F2.

| Arm | Change vs original E1 | What it tests |
|---|---|---|
| G1 | k=5 TRAIN-support history matching, blend 50% of retrieved *future increments* with original generated increments | Whether grounding the synthetic future in actual target evolution makes augmentation useful |
| G2 | Use **the exact G1 correction**, then keep the most consistent 50% generated samples | Whether prioritizing conditionally reliable synthetic windows improves accuracy further |

**Important control:** G1 and G2 have identical real/synthetic batch mixing: 25% synthetic items per 32-step epoch, 0.25 synthetic loss weight. G2 reduces the sampling pool (766→383), *not* the number of synthetic draws or training updates. The output histories and UrbanPG temporal fields are untouched. Both experiments share original E1 generator seed and checkpoint.

The target TRAIN support is the SAME first 383 windows used for E1 generator (`int(total_train*.8)-24`; verifies `num_support` in artifact), and never uses TRAIN query / valid / test labels for kNN. kNN uses a compact representation of history level, historical trend, variability and per-node means; the retrieved future is used only as a **conditional residual reference**, not copied as ground-truth for the synthetic history.

Correction for each sample and node/horizon:

```
delta_gen = y_synthetic - x_synthetic_last
delta_knn = weighted_mean_k(y_train_future - x_train_last)
delta_new = 0.5 * delta_gen + 0.5 * delta_knn
y_new = x_synthetic_last + delta_new
```

G2 selection score is `mean_abs(delta_gen - delta_knn)`, calculated exclusively from original synthesized tensors and TRAIN support.

**Limitations:** the kNN retrieval matches nodes by index within CAD5, not across cities; this is appropriate here because both candidate/real histories are from the same target-city node layout. Recovered future may still include negative actual flow: the earlier hard-clipping F1/F2 worsened results, so do **not** silently add it to this experiment. The kNN correction is a hypothesis, not a verified benefit.

## Run on server

From `UrbanPG_few_shot_github`:

```bash
export SRC=/home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth
export OLDROOT=experiments/reaugment_promptgain_20261130/outputs/CAD5_few_shot/seed6666
bash experiments/reaugment_conditional_20261130/run_g1_g2.sh
```

Requires existing `OLDROOT/E1/synthetic.pt`. Do not attempt to reconstruct generated samples from the uploaded JSON logs alone.

Logs for each arm:
- `conditional_audit.json`: source/output hashes, per-sample selected indices, kNN distances, conditional discrepancy distribution, generated future shift and history-future boundary continuity.
- `audit.json`: full real-vs-generated statistics after correction.
- `finetune/CAD5_few_shot/epoch_metrics.jsonl`: target training losses for real/synthetic samples, gradient norm, exact actual sample counts and validation MAE per epoch.
- `finetune/CAD5_few_shot/final_summary.json`, `train.csv`, `test.csv`: validation best and one final test.
- `experiment_summary.csv`: comparison against historical E1=12.876316.
- `run_manifest.json`: pretrained and original synthetic SHA256, Git commit, seed, dataset, selected arms.

Decision rule: choose by **validation MAE**, not test; compare G1 to original E1 and G2 to G1. E0 original UrbanPG test MAE=12.815503 is an external reference only. If improvement exists, replicate across other seeds and CAD3. If not, next change should revise how conditional future increments are learned, not stack more methods.
