# Source reliability calibration fix (2026-11-29)

## Scope
Branch: `experiment/pmme-f2-source-reliability-calibration-fix-20261129`
Parent: `experiment/pmme-f2-shape-reliability-source-mass-20261129`.

This branch **only fixes the existing Source-Only Shape Reliability Value-to-score calculation**. No new module, no change to F2 gradient weights, source/target OT pair costs, Sinkhorn, or official Stage-II.

## Root cause supported by previous seed-1 logs
The prior `observed = exp(-risk)` compresses typical normalized training-source errors (around 0.17–0.24) into scores around 0.8. Attention averaging and normalized marginal reweighting further weaken differences.
Mean `alpha_l1_shift` (180 SPV_OT_DIAG records, 60/city): METR-LA 0.00523, Shenzhen 0.00133, Chengdu 0.00259. This is **not** a claim that changing the score will improve test MAE.

## Minimal change
Keep all existing source-only Keys, source-city/per-key/horizon-band Value statistics, confidence shrinkage, feedback EMA, F2 alpha, OT marginal reweighting, and training schedule.

Use a **within-city risk contrast** calculated from the *same* existing Value risk table:
- `risk = mean + uncertainty * sqrt(var / support)` (unchanged).
- `center = mean(risk[observed_patterns])`.
- `spread = max(std(risk[observed_patterns]), 0.03)`.
- `contrast = sigmoid((center - risk) / (spread * risk_temperature))`.
- `observed = clip(exp(-risk / risk_temperature) * (0.5 + contrast), 0, 1)`.
- Keep `value = prior*(1-confidence) + confidence*observed` and original attention readout.

Why this particular correction: OT mass is normalized independently within each source city. City-wide constant error levels cannot change the relative mass, but pattern-level differences can. A uniform risk table gives contrast=0.5, leaving the old score **exactly unchanged**. Nonuniform risk is now more distinguishable without a new trainable parameter or new component.

## Verification and limitations
```bash
git checkout experiment/pmme-f2-source-reliability-calibration-fix-20261129
python -m unittest discover -s tests -p 'test_source_shape_reliability.py' -v
PMME_SPV_RUN_ROOT=./experiments/f2-calibration-fixed bash run_f2_shape_reliability_mass.sh
PMME_SPV_MASS_STRENGTH=0 PMME_SPV_RUN_ROOT=./experiments/f2-calibration-f2only bash run_f2_shape_reliability_mass.sh
```
The runner includes commit/config guards and preserves Stage-II. Both runs should use the same seed and commit.

Compare `reliability_error_correlation`, `reliability_max-min`, `alpha_l1_shift`, `alpha_ess_before/after`, and test MAE/RMSE at 10/60/120/180 minutes. More mass variation does **not** imply better target transfer. If reliability rank fails on independent source holdout data, score calibration alone is insufficient. Avoid using test-set results to tune the calibration constants.

**Status:** code and unit tests committed; full GPU experiments not yet executed in this branch.
