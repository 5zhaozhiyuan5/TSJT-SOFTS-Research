# UrbanPG H2–J1: controlled repair of weekday clock encoding

**Research status:** code submitted; GPU execution has NOT been performed.

## Why this version exists

H2 generation diagnostics show synthetic weekday=0 for every node and timestep; real target training windows have fractional weekday values (typically 1/7..4/7). Following the pipeline confirms two errors:

1. `reaugment_urbanpg.clock_features` divides an **already normalized** fractional weekday channel by 6; `urbanpg_inputs` then multiplies by 6 and **rounds** it, yielding synthetic weekday=0.
2. `model_fine.TemporalEmbedding.forward` directly converts an **already normalized** weekday float to `LongTensor`; all real weekdays in [0,1) also become index 0. Thus *repairing synthetic metadata without modifying the model would not change predictions*.

The J1 test fixes both issues, but isolates their effects with **three controlled arms**:

| Arm | UrbanPG temporal embedding | Training samples | Why |
| --- | --- | --- | --- |
| C0 | corrected weekday index `round(7*dow_frac)` | **real-only** | measures whether repairing the decoder alone helps |
| C1 | same corrected decoder | **original H2** synthetic.pt, whose weekdays remain zero | isolates augmentation effect without synthetic weekday fix |
| J1 | same corrected decoder | **H2 exact same synthetic flow/history/future**, weekdays restored from original anchor checkpoint | measures whether correcting synthesized weekdays helps |

**IMPORTANT:** J1 is **not** directly comparable with old H2 as a pure one-variable modification, because old H2 uses a buggy temporal decoder. The meaningful differences are J1−C1 (corrected synthetic weekday contribution) and J1−C0 (net augmentation effect with same corrected decoder). The old E0 MAE 12.8155 and H2 MAE 12.9156 are only historical context, not perfect controls.

The original H2 Model Zoo, VMAE, GRPO reward, 766 synthetic *flow sequences and future labels*, 25% synthetic sampling proportion, 0.25 synthetic loss weight, batch16, 32 steps/epoch, epochs500 and patience100 are unchanged. Generation stages do NOT rerun.

## Exact J1 reconstruction

Original ReAugment pipeline saved the five-tensor `anchor_top_variance.pt` (191 anchors) at `generator/UrbanPG/` and seeded NumPy with 6666 to select anchors with replacement. We replay the identical RNG to recover the weekday labels for exactly those 766 generated samples, from anchor `x_mark[...,1]*6`. The script checks that reconstructed anchor time-of-day matches existing H2 `synthetic.pt` exactly (tolerance 1e−5), and **aborts** on a mismatch. It also asserts flow history and future labels are bitwise identical to H2 before saving.

The output `J1/synthetic_clockfix.pt` has the same H2 traffic and target labels, only corrected fractional weekday metadata. `clock_repair_audit.json` documents weekday stats, source file SHA256, anchor alignment, and bitwise invariance.

## Run

At `UrbanPG_few_shot_github/`:

```bash
git switch experiment/urbanpg-h2-clockfix-j1-20261130
export SRC=/home/zhaozhiyuan/urbanpg_fewshot_20261129/checkpoints/source_pretrain_seed6666_attempt3/best_model.pth
export H2ROOT=experiments/reaugment_prompt_zoo_20261130/outputs/CAD5_few_shot/seed6666/H2
bash experiments/reaugment_h2_clockfix_20261130/run_j1.sh
```

The original experiment output must retain these paths:
- `$H2ROOT/synthetic.pt`
- `$H2ROOT/generator/UrbanPG/anchor_top_variance.pt`

If the anchor checkpoint was saved elsewhere, set `H2_ANCHORS=/absolute/path/anchor_top_variance.pt`. We deliberately do not guess the anchor mapping when the checkpoint is missing, because that would invalidate a strict H2-controlled comparison.

When preflight passes, three independent fine-tunes are run sequentially. To run only J1 after C0/C1: `ARMS=J1 bash .../run_j1.sh`.

## Diagnostics

- `run_manifest.json` source/H2/anchor SHA256 and Git/environment
- `prepare_j1.log`, `J1/clock_repair_audit.json`: corrected weekday, sample anchor matching, unchanged-flow checks
- `C0|C1|J1/train.log`: full training logs
- `C0|C1|J1/finetune/CAD5_few_shot/epoch_metrics.jsonl`: training, validation, real/synthetic loss, GPU peak, times, gradients
- `.../final_summary.json`: validation-chosen checkpoint and final test metrics
- `experiment_summary.csv`, `controlled_comparison.json`: focused controlled comparisons

## Caveats

This changes only the **adaptation-stage** UrbanPG temporal embedding, not the source-city pretraining stage. If the original UrbanPG checkpoint or input data encode weekday differently, the strict input-range checks should fail rather than silently changing semantics. It is a bug-fix experiment, **not a guaranteed accuracy improvement or a new research innovation**. Any improvement needs additional seeds and cities and a controlled comparison with the same decoder.
