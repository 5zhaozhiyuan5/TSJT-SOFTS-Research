# RAMP: Retrieval-Aware Multi-scale Low-Rank Prompt for UrbanPG

This branch adds a new target-city fine-tuning experiment. It does not modify
the original UrbanPG implementation, STCA, the pretrained convolution, or the
prediction head. The original Frequency Only branch and its archived results
remain unchanged and are used as the historical reference; they are not rerun.

## Research question

The previous Frequency Only run achieved CAD5 test MAE 12.5966 (Seed 6666),
with a larger improvement at later forecast horizons than at the first few
steps. Its frequency mask was shared across samples and its frequency
representation was based on one 12-step FFT. RAMP tests whether the target
city's few-shot training windows can provide complementary multi-scale
traffic-shape references, and whether a low-rank prompt can use them without
introducing a large number of trainable parameters.

## Three controlled experiment arms

All arms use the same supervised masked MAE objective, target-city split,
source checkpoint, seed, optimizer, batch size, early-stopping rule, and
frozen UrbanPG backbone.

| Arm | Multi-scale frequency | Train-only retrieval | Low-rank prompt | Purpose |
|---|---:|---:|---:|---|
| A | Yes | No | Yes | Test multi-scale frequency plus low-rank prompt |
| B | No (global spectrum only) | Yes | Yes | Test retrieval plus low-rank prompt |
| C | Yes | Yes | Yes | Test the complete RAMP combination |

The previous Frequency Only result is the historical baseline. Do not rerun
Control, Frequency Only, Consistency Only, or Full in this experiment.

### A: Multi-scale + Low-rank

Uses three complementary representations:
- full 12-step spectrum;
- recent-half spectrum;
- first-difference spectrum.

Each scale has a per-sample/per-node frequency selector. The selected
frequency features are encoded into low-rank coefficients and projected
through a shared rank-r basis into the temporal prompt.

### B: Retrieval + Low-rank

Uses the global spectrum to retrieve similar target-city training windows for
each node. The retrieved spectral descriptors are combined with the query
descriptor before generating low-rank prompt coefficients.

### C: Full RAMP

Combines the multi-scale descriptors and retrieval. Only this full arm adds a
learned reliability gate that receives spectral entropy, log-energy, and
retrieval confidence, and controls the strength of the low-rank residual
added to the original calendar prompt. Arms A and B use a unit residual gate
so their individual contributions remain easier to isolate.

For every arm, the resulting residual is added to the existing UrbanPG
calendar prompt. The original STCA and prediction head remain unchanged.

## Retrieval protocol and leakage controls

The mode bank is built only from the traffic-history channel of the target
city's training windows. It contains no future labels. Validation and test
windows are never inserted into the bank.

For every train, validation, and test query, bank windows whose history
interval overlaps the query history are excluded. The default exclusion
radius is 12 time steps, matching the 12-step input window. Validation/test
queries retrieve only from the fixed train-only bank; they never query other
validation/test samples.

Retrieval is node-specific: a query node is compared only with the same target
node in candidate training windows. Similarity uses normalized real/imaginary
spectral descriptors. Top-K values are aggregated with a temperature-scaled
softmax. Retrieval confidence combines top-1 similarity and the normalized
entropy of the retrieval weights.

No future target values are used for retrieval, no synthetic samples are
introduced, and no test metric is used for checkpoint selection.

## Default experiment settings

- Dataset: CAD5_few_shot (211 nodes)
- History / horizon: 12 / 12
- Seed: 6666
- Batch size: 16
- Epochs: 500 maximum
- Early stopping patience: 100
- Optimizer: Ranger
- Learning rate: 0.001
- Weight decay: 0.0001
- Gradient clipping: 5.0
- Low-rank dimension: 4
- Retrieval Top-K: 4
- Retrieval temperature: 0.2
- Initial residual scale: 0.05 (bounded below 0.1)
- No consistency loss

These defaults match the previous Frequency Only CAD5 run where possible.
The same source checkpoint is used for all three arms.

## Run

From UrbanPG_few_shot_github:

~~~bash
python tests/smoke_test_ramp.py
~~~

Run one arm:

~~~bash
python train_ramp.py \
  --experiment A \
  --data CAD5_few_shot \
  --seed 6666 \
  --batch_size 16 \
  --pretrained_weights_path /absolute/path/to/best_model.pth \
  --save_dir ./logs/RAMP_A_CAD5_seed6666
~~~

Replace A with B or C for the other arms.

Run A, B, and C sequentially:

~~~bash
bash run_ramp_ablation.sh
~~~

The launcher defaults to the checkpoint path used in the previous
Frequency Only run. If that path differs on the machine, override it:

~~~bash
PRETRAINED_WEIGHTS_PATH=/absolute/path/to/best_model.pth bash run_ramp_ablation.sh
~~~

Optional environment variables: DATA, SEED, DEVICE, BATCH_SIZE, EPOCHS,
and PATIENCE.

## Diagnostic outputs

Each arm writes to its own run directory:

- config.json: resolved experiment and environment settings.
- run.log: model, split, batch, epoch, checkpoint and final summaries.
- batch_metrics.jsonl: structured record for every training batch.
- epoch_metrics.csv: training/validation metrics and averaged module
  diagnostics for every epoch.
- gradient_diagnostics.csv: gradient norms and missing/zero/non-finite
  gradient counts by parameter group.
- parameter_updates.csv: per-epoch parameter delta norms for target node/time
  embeddings, RPR shared embedding, frequency selectors, low-rank prompt and
  reliability gate.
- valid_horizon_metrics.csv: validation metrics for each forecast horizon
  and epoch.
- test_horizon_metrics.csv: final test metrics for each forecast horizon.
- best_model.pth: checkpoint selected by validation MAE.
- diagnostic_summary.json: best-epoch module health, retrieval health and
  train-only-bank provenance checks.
- summary.json: final result and experiment configuration.

Important RAMP diagnostics include:
- frequency-mask mean/std for full, recent and difference scales;
- gate mean/std, residual alpha, residual norm and residual/calendar ratio;
- low-rank coefficient norm and basis norm;
- retrieval top-1/top-K similarity, top-1 weight, entropy, confidence,
  excluded-window fraction, valid candidate count and valid-query ratio;
- module-wise gradient norms and parameter updates;
- per-horizon MAE/RMSE/MAPE/WMAPE, peak GPU memory and training time.

The test split is evaluated once, after the best checkpoint has been selected
using validation MAE. The smoke test checks all three arms' forward pass,
finite outputs, overlap exclusion and backward gradients; it does not replace
the full GPU experiment.
