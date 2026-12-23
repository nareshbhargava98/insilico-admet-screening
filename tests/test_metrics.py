"""Known-answer tests for the hand-implemented classification metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from admet_screening.metrics import (
    accuracy,
    brier_score,
    confusion_matrix,
    evaluate_binary,
    precision_recall_f1,
    roc_auc,
    roc_curve,
)


def test_roc_auc_of_perfect_separator_is_one() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_score = np.array([0.01, 0.10, 0.20, 0.80, 0.90, 0.99])
    assert roc_auc(y_true, y_score) == pytest.approx(1.0)


def test_roc_auc_of_inverted_separator_is_zero() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_score = np.array([0.99, 0.90, 0.80, 0.20, 0.10, 0.01])
    assert roc_auc(y_true, y_score) == pytest.approx(0.0)


def test_roc_auc_of_constant_scores_is_one_half() -> None:
    y_true = np.array([0, 1, 0, 1])
    y_score = np.full(4, 0.42)
    assert roc_auc(y_true, y_score) == pytest.approx(0.5)


def test_roc_auc_matches_hand_computed_mann_whitney_value() -> None:
    # Positives score 0.4 and 0.8; negatives score 0.1, 0.5, 0.9.
    # Pairwise wins: 0.4 beats 0.1 only (1); 0.8 beats 0.1 and 0.5 (2) -> 3/6.
    y_true = np.array([1, 1, 0, 0, 0])
    y_score = np.array([0.4, 0.8, 0.1, 0.5, 0.9])
    assert roc_auc(y_true, y_score) == pytest.approx(3.0 / 6.0)


def test_roc_auc_counts_ties_as_half_credit() -> None:
    y_true = np.array([1, 0])
    y_score = np.array([0.5, 0.5])
    assert roc_auc(y_true, y_score) == pytest.approx(0.5)


def test_roc_curve_starts_at_origin_and_ends_at_unit_corner() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.4, 0.6, 0.9])
    fpr, tpr, _ = roc_curve(y_true, y_score)
    assert fpr[0] == pytest.approx(0.0)
    assert tpr[0] == pytest.approx(0.0)
    assert fpr[-1] == pytest.approx(1.0)
    assert tpr[-1] == pytest.approx(1.0)


def test_confusion_matrix_and_derived_rates_are_consistent() -> None:
    y_true = np.array([1, 1, 1, 0, 0, 0, 0])
    y_score = np.array([0.9, 0.7, 0.2, 0.8, 0.4, 0.1, 0.05])
    counts = confusion_matrix(y_true, y_score, threshold=0.5)
    assert counts == {"tp": 2, "fp": 1, "tn": 3, "fn": 1}

    assert accuracy(y_true, y_score) == pytest.approx(5.0 / 7.0)

    precision, recall, f1 = precision_recall_f1(y_true, y_score)
    assert precision == pytest.approx(2.0 / 3.0)
    assert recall == pytest.approx(2.0 / 3.0)
    assert f1 == pytest.approx(2.0 / 3.0)


def test_brier_score_equals_mean_squared_error() -> None:
    y_true = np.array([1, 0, 1, 0])
    y_prob = np.array([0.8, 0.3, 0.6, 0.1])
    expected = (0.2**2 + 0.3**2 + 0.4**2 + 0.1**2) / 4.0
    assert brier_score(y_true, y_prob) == pytest.approx(expected)
    assert math.isclose(brier_score(y_true, y_true.astype(float)), 0.0)


def test_evaluate_binary_bundles_the_full_panel() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.7, 0.9])
    panel = evaluate_binary(y_true, y_prob)
    assert panel.n_samples == 4
    assert panel.positive_rate == pytest.approx(0.5)
    assert panel.roc_auc == pytest.approx(1.0)
    assert panel.accuracy == pytest.approx(1.0)
    assert panel.confusion["fp"] == 0


def test_metrics_reject_single_class_and_bad_probabilities() -> None:
    with pytest.raises(ValueError):
        roc_auc(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.9]))
    with pytest.raises(ValueError):
        brier_score(np.array([0, 1]), np.array([-0.1, 0.5]))
    with pytest.raises(ValueError):
        roc_auc(np.array([0, 2]), np.array([0.1, 0.9]))
