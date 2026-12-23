---
name: validate-and-recalibrate-model
description: Retrain, evaluate and recalibrate the endpoint models, and report honestly on whether the resulting scores are usable.
---

# Skill: Validate and recalibrate the models

Use this workflow after changing the training data, the feature set or the
hyper-parameters.

## Steps

1. Regenerate the synthetic training set deterministically:
   `python -m admet_screening.synthetic_data --seed <seed>`.
2. Refit with `ADMETScreener.fit_default(config=TrainingConfig(...))`.
3. Inspect the training-loss history and confirm it is monotonically
   decreasing; a rising loss means the learning rate is too large.
4. Report the held-out panel per endpoint: ROC-AUC, accuracy, precision,
   recall, Brier score and the confusion matrix. Always report the positive
   rate alongside accuracy, because these endpoints are imbalanced and
   accuracy alone is misleading.
5. Check calibration: the Brier score must not exceed the no-skill value
   `p(1-p)` computed from the base rate. If it does, the calibrator is not
   helping and the model should not be used.
6. Re-run the test suite (`python -m pytest -q`). The suite asserts
   determinism, additive explanation consistency and minimum AUC thresholds.
7. Record what changed, the seed, and the resulting metrics.

## Output contract

A before/after metric table, a calibration verdict per endpoint, and a plain
statement of whether the change improved, degraded or did not move
performance.

## Stop conditions

- Never report a metric computed on the training split as if it were
  validation performance.
- Never describe the models as validated against real chemistry; the data are
  simulated and the models are for method demonstration only.
