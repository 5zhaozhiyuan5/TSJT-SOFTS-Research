# F2 + Source-Only Shape Reliability Mass Calibration (2026-11-29)

## Branch and contract

Branch: `experiment/pmme-f2-shape-reliability-source-mass-20261129`

This is a **new experiment branch** based on the previous shared pattern/value experiment.
The old pairwise target-conditioned pattern/cost formulation is NOT activated in this
runner. Stage-II stays untouched. The original F2 gradient adaptation and
GeomLoss Sinkhorn code stay in place.

**Second-module inputs: SOURCE histories, SOURCE forecasts, SOURCE labels,
and SOURCE city IDs only.** The target still enters original F2, not the
shape reliability module.

### Computation

1. `extract_shape_query(source_history)` extracts 12-point node/window
   z-normalized history curves. Lengths are interpolated to the same
   point count. The shape distance is half cosine-curve distance plus
   half cosine-first-difference distance.
2. Source-only balanced snapshots initialize 16 shape Keys using iterative
   shape-aware K-means. The learned Keys are then frozen to keep Value indices
   stable. No forecast error enters Key training.
3. Each SOURCE query attends to Top-4 learned Keys. The SOURCE-only Value
   store contains per-city/per-key/per-short-mid-long-band normalized forecast
   error mean, variance and EMA effective support.
4. Each source OT atom reads pattern-level forecast reliability
   `r_j in [0,1]` by attention-weighted Value lookup, averaged across the
   three forecast bands. An unobserved pattern has a neutral prior.
5. The only OT modification is F2's **source marginal alpha**:

   `gate_j = 0.15 + 0.85*r_j`

   `m_j = (1-strength) + strength*gate_j`

   `alpha_new_j = alpha_F2_j*m_j / sum_k(alpha_F2_k*m_k)`

   `beta_F2` is unchanged, the OT ground cost is unchanged, and GeomLoss is
   invoked as before on `SamplesLoss(alpha_new, x, beta, y)`.

6. After each optimizer step, source predictions/labels from that training
   iteration update the city-conditioned Value error moments by EMA. The
   next epoch reads the updated Values. Keys remain frozen.

### Critical precautions

- This experiment uses **training-source prediction errors** as provisional
  Value feedback; these errors can be optimistically biased. Research-grade
  reliability estimates should be validated with an independent source
  calibration split or out-of-fold predictions before publication.
- Source histories are resampled to 12 points. This requires the source-city
  historical windows to represent comparable real-time spans; interpolation
  alone does not correct different physical time coverage.
- Source prediction horizon is divided into 3 equal-width bands. Their
  physical durations must be checked for each dataset.
- The Value's effective count is an EMA estimate of support **within batches**,
  not an independent cumulative sample count across epochs.
- The module only redistributes the **unit total** of source OT mass; it
  cannot reduce OT's total transported mass. Final pairwise assignments are
  still decided by the original F2 cost and Sinkhorn constraints.
- GeomLoss returns the OT loss, not a full explicit transport matrix.
  `alpha_l1_shift` and ESS diagnose marginal changes but do not alone prove
  improved downstream transfer.

## Run

```bash
git checkout experiment/pmme-f2-shape-reliability-source-mass-20261129
python -m unittest discover -s tests -p 'test_source_shape_reliability.py' -v
bash run_f2_shape_reliability_mass.sh
```

Run an F2-only identity control on **the same commit** using a separate run
root, so the runner's commit/config safeguards are preserved:

```bash
PMME_SPV_MASS_STRENGTH=0 PMME_SPV_RUN_ROOT=./experiments/f2-shape-only-control \
bash run_f2_shape_reliability_mass.sh
```

Test sensitivity, keeping seed and all other settings equal:

```bash
PMME_SPV_MASS_STRENGTH=0.15 PMME_SPV_RUN_ROOT=./experiments/f2-shape-m015 \
bash run_f2_shape_reliability_mass.sh
PMME_SPV_MASS_STRENGTH=0.35 PMME_SPV_RUN_ROOT=./experiments/f2-shape-m035 \
bash run_f2_shape_reliability_mass.sh
PMME_SPV_MASS_STRENGTH=0.60 PMME_SPV_RUN_ROOT=./experiments/f2-shape-m060 \
bash run_f2_shape_reliability_mass.sh
```

Optional runner overrides: `PMME_SPV_STAGE1_EPOCHS`,
`PMME_SPV_STAGE2_EPOCHS`, `PMME_SPV_DAEPOCH`, `PMME_SPV_SEED`,
`PMME_SPV_GPU`, `PMME_SPV_PATTERNS`, `PMME_SPV_TEMPERATURE`,
`PMME_SPV_BANK_INTERVAL`, `PMME_SPV_BANK_PER_CITY`,
`PMME_SPV_VALUE_EMA`, `PMME_SPV_LOG_INTERVAL`.

Set `PMME_SPV_COST_STRENGTH=0` in custom invocations. Any nonzero
cost strength now raises an error by design.

## Diagnostics

Each run records:

- `PMME_SPV_CONFIG`: activation, source-only flag, pattern settings.
- `SPV_BANK_FITTED`: source-only Key fit, pattern count and source atoms.
- `SPV_OT_DIAG`: per source city, source atoms, reliability
  min/mean/max, source-error correlation, mass strength,
  `alpha_l1_shift`, ESS before/after, mass maximum before/after,
  occupied patterns and flags `pair_cost_modified=false`,
  `beta_modified=false`.
- `SPV_BANK_UPDATE`: Value updates by source city.
- `shared_pattern_value_bank.pt`: frozen shape Keys and city Value moments.

## File touch points

- `model/Meta_Models/source_shape_reliability.py`: new source-only
  Key/Value implementation and marginal gate.
- `model/Meta_Models/PMME.py`: source-only hook after F2 weights and
  before `SamplesLoss`; removes target-conditioned SPV cost path when
  this experiment is active.
- `run_f2_shape_reliability_mass.sh`: isolated run and F2-only control.
- `tests/test_source_shape_reliability.py`: CPU shape/feedback/marginal tests.

The earlier `shared_pattern_value_ot.py` and its original runner are retained
as historical experiment files but are not imported or run by the new path.
