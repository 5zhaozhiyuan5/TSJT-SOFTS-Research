# UrbanPG × ReAugment: PromptGain controlled experiments (2026-11-30)

**Base:** `experiment/urbanpg-reaugment-d0-d1-diagnostics-20261130`; unchanged UrbanPG backbone and target prompt architecture.
**Source:** `reaugment_urbanpg.py` and `third_party/ReAugment/reaugment/pipeline.py` from repository. Vendor code is untouched.
**Goal:** Determine whether synthetic data selected by UrbanPG prompt-adaptation feedback improves CAD5 test MAE over original source-pretrained, real-only UrbanPG.

## Test matrix

| ID | Generator | Prompt reward mode | Weight | Final latent noise temperature | Synthetic sample ratio | Synthetic loss weight |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| E0 | None | — | — | — | 0 | 0 |
| E1 | VMAE + official GRPO | zoo | 0 | 1.0 | 0.25 | 0.25 |
| E2 | E1 + original virtual SGD PromptGain | virtual | 0.2 | 1.0 | 0.25 | 0.25 |
| E3 | E1 + batch gradient-alignment PromptGain | grad | 0.2 | 1.0 | 0.25 | 0.25 |
| E4 | E3, conservative output sampling | grad | 0.2 | 0.5 | 0.25 | 0.25 |

All have batch=16, steps_per_epoch=32, seed=6666, fixed source checkpoint, unchanged target train/val/test partition and **validation-only** checkpoint selection. E1 corresponds to the original GRPO variant already investigated in D1 (E2 there); do **not** confuse with D1's VMAE-only E1. Historical D1 E0=12.8155 and GRPO=12.8711 are provisional references; rerun for consistent experiment artifacts if needed.

## Scientific controls and caveats

1. **E1 vs E0** measures whether GRPO-based synthetic data helps. E2 vs E1 isolates virtual PromptGain; E3 vs E1 isolates gradient-feedback reward; E3 vs E2 compares two reward definitions; E4 vs E3 isolates *final-generation latent noise scale* (GRPO stays unchanged).
2. With current upstream implementation, **PromptGain returns one reward per synthetic minibatch, broadcast across examples**; this is a *batch-level* gradient-alignment test, not per-example selection. Do not claim sample-level utility learning. If this succeeds, only then consider per-example influence estimation.
3. Gradient feedback uses cosine between the mean synthetic-prompt gradient and the fixed query-prompt gradient (computed after eight prompt warmup steps). It approximates first-order alignment, **not actual validation improvement**. Virtual feedback instead measures a single prompt-only SGD step on a held-out *TRAIN* feedback block.
4. The feedback query is from TRAIN windows only (blocked with an embargo), not the official target validation/test. The generator uses only 383 support windows with a 24-window embargo and 102 feedback windows for CAD5 at the current split.
5. The source UrbanPG prompt parameters are freshly initialized for each generator reward feedback model. They are separate from the fine-tuning model; the pretrained backbone remains frozen.
6. ReAugment's zoo is an iTransformer ensemble, not UrbanPG. E2/E3 specifically test whether adding UrbanPG task feedback closes that architecture mismatch.
7. **MAE is the primary metric**, RMSE secondary; MAPE on synthetic near-zero targets is numerically fragile. Compare final models on the fixed original CAD5 test set **once**, after selecting hyperparameters on validation.
8. Keep `E3` and `E4` generation seeds the same; only `--generation_temperature` differs. As implemented, each generates with a freshly trained but identically seeded model; verify pretrained prior checkpoint hashes are the same before attributing differences exclusively to temperature.
9. Save separate generator logs, reward JSONL, synthetic audits, `train.csv`, `test.csv`, GPU peak memory, elapsed time and checkpoints. Current upstream GRPO prints policy_loss but does not export group-advantage std or prior gradient norm; those require additional instrumentation and should not be claimed as available.
10. **No performance claim is made before running these experiments.** If E2/E3 do not beat E0 on validation, do not sweep test-set metrics to select a winner. Expand seeds (1, 2026) and CAD3 only after a promising CAD5 result.

## Commands

```bash
cd UrbanPG_few_shot_github
export SRC=/absolute/path/to/source_pretrain_seed6666_attempt3/best_model.pth
bash experiments/reaugment_promptgain_20261130/run_e0_e4.sh
```

Outputs are saved to `experiments/reaugment_promptgain_20261130/outputs/` under separate E0–E4 directories. The runner requires the source checkpoint and CUDA environment; no retraining is performed by committing these files.

## Optional next steps (not part of E0–E4)

Only if gradient feedback improves validation: isolate 0.1 vs 0.2 reward weights, then check per-example gradients and GRPO reward/advantage variance. Do not combine with RPR / SCNP or another module in the first experiment.
