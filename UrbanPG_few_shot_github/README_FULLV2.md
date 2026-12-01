# UrbanPG Full-V2: Dynamic Traffic-Pattern Consistency

This branch adds one targeted revision to the existing Frequency + Consistency
fine-tuning experiment. It does not add a third model component, alter the
frequency prompt, replace RPR, or modify the UrbanPG backbone/STCA.

## What changes in Full-V2

1. **Dynamic consistency representation.** The previous consistency feature
   was normalized_traffic * (1 + temporal_prompt) + node_prompt. Full-V2
   compares normalized_traffic * (1 + temporal_prompt) and removes the
   static node-identity prompt only from the auxiliary consistency objective.
   The prediction path still uses the original node prompt and is unchanged.
2. **Training-only empirical negative filtering.** diagnose_fullv2.py
   samples first-difference traffic-shape vectors from the target training
   windows, computes their pairwise cosine-similarity distribution, and
   exports P50/P75/P90/P95/P99. The training runner reads P95 as the
   similarity threshold. Validation and test indices are not instantiated or
   used by the diagnostic.
3. **Independent random streams.** With --independent_rng_streams, the
   DataLoader shuffle, RPR replacement, weak-view augmentation, and sampled
   node indices use separate seeded generators. This makes comparisons between
   future Full-V2 and frequency-only runs easier to reproduce.
4. **Additional representation diagnostics.** Batch and epoch logs include
   traffic, temporal-prompt, node-prompt, dynamic-context and full-context RMS
   values, plus node-to-dynamic and temporal-to-traffic ratios.

The frequency prompt, lambda_cons=0.05, nce_weight=0.1, augmentation
strength, optimizer, supervised objective, and early-stopping rule are not
changed by Full-V2.

## Step 1: offline diagnostics (no training)

Run from UrbanPG_few_shot_github:

~~~bash
python diagnose_fullv2.py \
  --data CAD5_few_shot \
  --input_len 12 \
  --output_len 12 \
  --batch_size 16 \
  --device cuda:0 \
  --seed 6666 \
  --pretrained_weights_path /path/to/source_pretrain/best_model.pth \
  --target_checkpoint /path/to/previous_full/best_model.pth \
  --output_dir ./diagnostics/fullv2_cad5_seed6666
~~~

The target checkpoint should be the already completed Full run's
best_model.pth; do not train it again. If the two checkpoint arguments are
omitted together, the script still computes the training-only pattern
similarity distribution, but skips prompt-representation diagnostics.

Outputs:

- fullv2_diagnostic.json: recommended P95 threshold and optional
  representation diagnostics.
- pattern_similarity_quantiles.csv: training-only similarity quantiles.
- representation_diagnostics.csv: full-vs-dynamic positive cosine,
  augmentation magnitude, and prompt component norms (when checkpoints are
  supplied).

The diagnostic reads only training indices/windows. It does not evaluate
validation or test data and does not update model parameters.

## Step 2: train exactly one Full-V2 run

After Step 1 finishes, run:

~~~bash
python train_fine_personalized.py \
  --data CAD5_few_shot \
  --input_dim 3 \
  --channels 256 \
  --num_nodes 211 \
  --input_len 12 \
  --output_len 12 \
  --batch_size 16 \
  --seed 6666 \
  --pretrained_weights_path /path/to/source_pretrain/best_model.pth \
  --save_dir ./logs/urbanpg_fullv2_cad5_seed6666 \
  --consistency_representation dynamic_prompt \
  --similarity_threshold_file ./diagnostics/fullv2_cad5_seed6666/fullv2_diagnostic.json \
  --independent_rng_streams
~~~

All other optional adapters (RevIN, output calibration, history adapter,
regression LoRA and personalization EMA) remain disabled by default. Frequency
prompt and consistency remain enabled. The original training entry point
defaults to full_prompt, preserving its historical behavior unless the
Full-V2 arguments above are supplied.

## Comparison policy

Do not rerun the previous four Seed-6666 experiments. Compare the single
Full-V2 result with the already archived Control, Frequency Only, Consistency
Only and Full results as an initial diagnostic. Because this branch introduces
isolated random streams, the Seed-6666 comparison is not a perfectly paired
random-stream comparison with historical runs; treat it as a screening result.

Only if Full-V2 improves validation and test MAE over the historical
Frequency Only result should the next stage use new seeds (2026 and 1) for
paired Full-V2 vs Frequency Only runs under the same independent RNG scheme.

## Logs

The training runner continues to save the standard detailed logs and now also
records:

- effective threshold and diagnostic JSON path in config.json / run.log;
- RNG stream seeds in run.log;
- prompt component RMS values and ratios in batch_metrics.jsonl and
  epoch_metrics.csv;
- threshold used, negative-pair ratio, excluded-pair ratio, valid-anchor ratio,
  and InfoNCE statistics for every batch.

## Smoke test

~~~bash
python tests/smoke_test_personalized_ft.py
~~~

The smoke test checks dynamic representation shapes, that dynamic mode
excludes the node prompt, reproducibility of weak-view augmentation and RPR
streams, and gradient flow through the trainable prompt parameters.
