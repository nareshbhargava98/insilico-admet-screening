"""Numerical tests for the NumPy learning layer."""

from __future__ import annotations

import numpy as np
import pytest

from admet_screening.metrics import brier_score, roc_auc
from admet_screening.model import (
    LogisticRegression,
    PlattCalibrator,
    StandardScaler,
    TrainingConfig,
    sigmoid,
    train_validation_split,
)


def _linearly_generated_data(
    n: int = 4000, seed: int = 7
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    true_w = np.array([1.5, -2.0, 0.75])
    true_b = 0.4
    probs = sigmoid(x @ true_w + true_b)
    y = (rng.random(n) < probs).astype(np.float64)
    return x, y, true_w, true_b


def test_sigmoid_is_stable_at_extreme_logits() -> None:
    values = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    assert np.all(np.isfinite(values))
    assert values[0] == pytest.approx(0.0, abs=1e-12)
    assert values[1] == pytest.approx(0.5)
    assert values[2] == pytest.approx(1.0, abs=1e-12)


def test_standard_scaler_produces_zero_mean_unit_variance() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(loc=50.0, scale=7.0, size=(200, 4))
    z = StandardScaler().fit_transform(x)
    assert np.allclose(z.mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(z.std(axis=0), 1.0, atol=1e-12)


def test_standard_scaler_leaves_constant_columns_finite() -> None:
    x = np.column_stack([np.ones(10), np.arange(10.0)])
    z = StandardScaler().fit_transform(x)
    assert np.all(np.isfinite(z))
    assert np.allclose(z[:, 0], 0.0)


def test_gradient_descent_recovers_the_generating_coefficients() -> None:
    x, y, true_w, true_b = _linearly_generated_data()
    model = LogisticRegression(
        config=TrainingConfig(learning_rate=0.5, n_iterations=20000, l2=0.0)
    ).fit(x, y)

    assert model.weights_ is not None
    assert np.allclose(model.weights_, true_w, atol=0.15)
    assert model.intercept_ == pytest.approx(true_b, abs=0.15)


def test_training_loss_decreases_monotonically() -> None:
    x, y, _, _ = _linearly_generated_data(n=800, seed=11)
    model = LogisticRegression(
        config=TrainingConfig(learning_rate=0.1, n_iterations=400, l2=1e-3)
    ).fit(x, y)
    history = np.asarray(model.loss_history_)
    assert history.size > 1
    assert np.all(np.diff(history) <= 1e-12)


def test_l2_regularisation_shrinks_the_weight_norm() -> None:
    x, y, _, _ = _linearly_generated_data(n=600, seed=3)
    unpenalised = LogisticRegression(
        config=TrainingConfig(n_iterations=3000, l2=0.0)
    ).fit(x, y)
    penalised = LogisticRegression(
        config=TrainingConfig(n_iterations=3000, l2=1.0)
    ).fit(x, y)
    assert np.linalg.norm(penalised.weights_) < np.linalg.norm(unpenalised.weights_)


def test_model_separates_a_cleanly_separable_problem() -> None:
    rng = np.random.default_rng(5)
    x = np.vstack([rng.normal(-3.0, 0.4, (150, 2)), rng.normal(3.0, 0.4, (150, 2))])
    y = np.r_[np.zeros(150), np.ones(150)]
    model = LogisticRegression(config=TrainingConfig(n_iterations=3000)).fit(x, y)
    assert roc_auc(y, model.predict_proba(x)) == pytest.approx(1.0)
    assert np.array_equal(model.predict(x), y.astype(np.int64))


def test_training_is_deterministic_for_a_fixed_seed() -> None:
    x, y, _, _ = _linearly_generated_data(n=500, seed=21)
    config = TrainingConfig(n_iterations=500, seed=99)
    first = LogisticRegression(config=config).fit(x, y)
    second = LogisticRegression(config=config).fit(x, y)
    assert np.array_equal(first.weights_, second.weights_)
    assert first.intercept_ == second.intercept_


def test_platt_calibration_improves_an_over_confident_score() -> None:
    rng = np.random.default_rng(13)
    y = (rng.random(2000) < 0.3).astype(np.float64)
    # Informative but badly scaled logits: correct ordering, wrong magnitude.
    logits = 6.0 * (y - 0.5) + rng.normal(0.0, 2.0, 2000) + 4.0

    raw = sigmoid(logits)
    calibrated = PlattCalibrator().fit(logits, y).transform(logits)

    assert roc_auc(y, calibrated) == pytest.approx(roc_auc(y, raw), abs=1e-9)
    assert brier_score(y, calibrated) < brier_score(y, raw)
    assert calibrated.mean() == pytest.approx(y.mean(), abs=0.05)


def test_stratified_split_preserves_class_balance_and_partitions_data() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(400, 3))
    y = (rng.random(400) < 0.25).astype(np.float64)

    x_tr, y_tr, x_val, y_val = train_validation_split(
        x, y, validation_fraction=0.25, seed=42
    )
    assert x_tr.shape[0] + x_val.shape[0] == 400
    assert y_tr.size + y_val.size == 400
    assert y_val.mean() == pytest.approx(y.mean(), abs=0.03)
    assert y_tr.sum() + y_val.sum() == y.sum()


def test_invalid_hyperparameters_are_rejected() -> None:
    with pytest.raises(ValueError):
        TrainingConfig(learning_rate=0.0)
    with pytest.raises(ValueError):
        TrainingConfig(l2=-1.0)
    with pytest.raises(RuntimeError):
        LogisticRegression().predict_proba(np.zeros((1, 3)))
