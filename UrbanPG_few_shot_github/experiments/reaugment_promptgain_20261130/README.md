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

## Telemetry / debug inventory

Run artifacts are kept under `outputs/<dataset>/seed<seed>/<arm>/`. The runner writes `run_manifest.json` (including the **SHA256 of the reused pretrained checkpoint**) and runs `collect_results.py` at the end to create `experiment_summary.json` and `experiment_summary.csv`.

| Artifact | Granularity | Analysis |
| --- | --- | --- |
| `generate.log` | every generator console event | model zoo training loss, VMAE per epoch, GRPO progress and timestamps |
| `rewards.jsonl` | **every candidate reward call** | reward mode, base reward mean/std, mixed mean/std, gain and query MAE / gradient norms |
| `vmae_updates.jsonl` | **every VMAE optimizer update** | reconstruction MSE, KL, total loss, parameter gradient norm and GPU peak |\n| `grpo_updates.jsonl` | **every GRPO optimizer update** | group reward variance, fraction nearly constant reward, advantage std, policy loss, log-prob, prior grad norm, peak allocated CUDA bytes |
| `grpo_summary.json` | generator completion | absolute and relative movement of prior parameters |
| `anchor_diagnostics.json` | generator initialization | selected anchor variance distribution |
| `generation_diagnostics.json` | generated artifact | generated flow min/max/mean/std and history–future boundary jump mean/p99 |
| `audit.json` | generated artifact vs original train | real/synthetic scale and temporal continuity |
| `finetune.log` | each epoch + batch console | real and synthetic losses, validation MAE, best checkpoint |
| `finetune/<dataset>/epoch_metrics.jsonl` | **every finetuning epoch** | split losses, actual sampled real/synthetic counts, effective synthetic ratio, gradient norm, epoch seconds, CUDA peak |
| `finetune/<dataset>/config.json` | finetune start | argument values, real+synthetic dataset length, reference scaler |
| `finetune/<dataset>/final_summary.json` | end-of-training **single test pass** | best validation epoch, test MAE/RMSE/MAPE/WMAPE, optimizer steps, time, allocated peak bytes |
| `finetune/<dataset>/train.csv`, `test.csv` | epoch/horizon | compatible tabular reports |

Important interpretation: PromptGain is currently **batch-level**. Its scalar shifts each generated example's reward equally **within that batch and group draw**, so group differences can be inspected in `grpo_updates.jsonl`; do not claim per-window reliability scores. `torch.cuda.max_memory_allocated` measures peak allocated tensors, **not** process-reserved or total GPU occupancy. Training gradients are **pre-clipping** norms. Source model checkpoint is only loaded, never retrained by these scripts.

### Post-run diagnostic decision checklist

1. Reward mode and weight: verify `rewards.jsonl` has nonzero gain in E2/E3, and that E1 has `zoo` mode. Check reward group std and fraction below `1e-5`; no variation makes advantage learning weak.
2. GRPO health: verify `prior_grad_norm` stays finite, `grpo_summary.json` has a nonzero prior parameter change, and no unexpected policy loss spike dominates.
3. Sequence quality: compare generated boundary jumps/p99 and min/max with original TRAIN data before evaluating the target model. No MAE claim from mean/std matching alone.
4. Finetune mixing: verify **actual** synthetic sampling percentage is 25%, count of optimizer steps matches 32 per epoch, and synthetic vs real losses are both reported.
5. Selection: best checkpoint uses target validation only; evaluate target TEST once after training and compare E2/E3/E4 against E0.
6. Keep at least three seeds for reproducibility if results look promising. Current diagnostics have not been validated on the user's CUDA server yet.

CPU syntax/smoke check:

```bash
python -m py_compile reaugment_urbanpg.py train_fine.py \
  experiments/reaugment_promptgain_20261130/collect_results.py
bash -n experiments/reaugment_promptgain_20261130/run_e0_e4.sh
python experiments/reaugment_promptgain_20261130/test_reward_math.py
```

These checks require local Python, PyTorch and the vendored dependencies; they do **not** substitute for a real GPU run.
