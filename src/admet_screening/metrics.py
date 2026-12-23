"""Binary classification metrics implemented from their definitions.

No third-party machine-learning library is used. Every metric below follows
the standard textbook definition:

* ROC-AUC is computed from the Mann-Whitney U statistic with mid-ranks for
  ties, which is numerically identical to the area under the ROC curve
  (Hanley and McNeil, 1982, Radiology 143, 29-36).
* The Brier score is the mean squared error of probabilistic forecasts
  (Brier, 1950, Monthly Weather Review 78, 1-3).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

__all__ = [
    "BinaryMetrics",
    "accuracy",
    "brier_score",
    "confusion_matrix",
    "evaluate_binary",
    "precision_recall_f1",
    "roc_auc",
    "roc_curve",
]


def _as_label_array(y_true: np.ndarray) -> np.ndarray:
    labels = np.asarray(y_true, dtype=np.float64).ravel()
    if labels.size == 0:
        raise ValueError("y_true must not be empty")
    if not np.all(np.isin(labels, (0.0, 1.0))):
        raise ValueError("y_true must contain only 0 and 1")
    return labels


def _as_score_array(y_score: np.ndarray, expected: int) -> np.ndarray:
    scores = np.asarray(y_score, dtype=np.float64).ravel()
    if scores.size != expected:
        raise ValueError("y_true and y_score must have the same length")
    if not np.all(np.isfinite(scores)):
        raise ValueError("y_score must be finite")
    return scores


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Area under the ROC curve via mid-rank Mann-Whitney U.

    Returns ``1.0`` for a perfect separator, ``0.5`` for random scores and
    ``0.0`` for a perfectly inverted separator. Raises if one class is absent.
    """
    labels = _as_label_array(y_true)
    scores = _as_score_array(y_score, labels.size)

    n_pos = float(np.sum(labels == 1.0))
    n_neg = float(np.sum(labels == 0.0))
    if n_pos == 0.0 or n_neg == 0.0:
        raise ValueError("ROC-AUC is undefined when only one class is present")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)

    index = 0
    while index < sorted_scores.size:
        stop = index
        while stop + 1 < sorted_scores.size and sorted_scores[stop + 1] == sorted_scores[index]:
            stop += 1
        mid_rank = 0.5 * ((index + 1) + (stop + 1))
        ranks[order[index : stop + 1]] = mid_rank
        index = stop + 1

    rank_sum_positive = float(np.sum(ranks[labels == 1.0]))
    u_statistic = rank_sum_positive - n_pos * (n_pos + 1.0) / 2.0
    return float(u_statistic / (n_pos * n_neg))


def roc_curve(
    y_true: np.ndarray, y_score: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(fpr, tpr, thresholds)`` at every distinct score threshold."""
    labels = _as_label_array(y_true)
    scores = _as_score_array(y_score, labels.size)

    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    sorted_scores = scores[order]

    tps = np.cumsum(sorted_labels)
    fps = np.cumsum(1.0 - sorted_labels)

    distinct = np.r_[np.flatnonzero(np.diff(sorted_scores)), sorted_scores.size - 1]
    tps = np.r_[0.0, tps[distinct]]
    fps = np.r_[0.0, fps[distinct]]
    thresholds = np.r_[np.inf, sorted_scores[distinct]]

    n_pos = tps[-1]
    n_neg = fps[-1]
    if n_pos == 0.0 or n_neg == 0.0:
        raise ValueError("ROC curve is undefined when only one class is present")
    return fps / n_neg, tps / n_pos, thresholds


def confusion_matrix(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5
) -> dict[str, int]:
    """Return ``tp``, ``fp``, ``tn`` and ``fn`` counts at ``threshold``."""
    labels = _as_label_array(y_true)
    scores = _as_score_array(y_score, labels.size)
    predicted = (scores >= threshold).astype(np.float64)
    return {
        "tp": int(np.sum((predicted == 1.0) & (labels == 1.0))),
        "fp": int(np.sum((predicted == 1.0) & (labels == 0.0))),
        "tn": int(np.sum((predicted == 0.0) & (labels == 0.0))),
        "fn": int(np.sum((predicted == 0.0) & (labels == 1.0))),
    }


def accuracy(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> float:
    """Fraction of correct hard predictions at ``threshold``."""
    counts = confusion_matrix(y_true, y_score, threshold)
    total = sum(counts.values())
    return float((counts["tp"] + counts["tn"]) / total)


def precision_recall_f1(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5
) -> tuple[float, float, float]:
    """Return ``(precision, recall, f1)`` for the positive class.

    Precision and recall are defined as ``0.0`` when their denominator is zero,
    which is the usual convention for degenerate operating points.
    """
    counts = confusion_matrix(y_true, y_score, threshold)
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    return float(precision), float(recall), float(f1)


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean squared error between predicted probabilities and labels."""
    labels = _as_label_array(y_true)
    probs = _as_score_array(y_prob, labels.size)
    if np.any(probs < 0.0) or np.any(probs > 1.0):
        raise ValueError("Brier score requires probabilities in [0, 1]")
    return float(np.mean((probs - labels) ** 2))


@dataclass(frozen=True, slots=True)
class BinaryMetrics:
    """Container for the evaluation metrics of one endpoint."""

    n_samples: int
    positive_rate: float
    roc_auc: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    brier_score: float
    confusion: dict[str, int]
    threshold: float = 0.5

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable representation."""
        return asdict(self)


def evaluate_binary(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> BinaryMetrics:
    """Compute the full metric panel for one binary endpoint."""
    labels = _as_label_array(y_true)
    probs = _as_score_array(y_prob, labels.size)
    precision, recall, f1 = precision_recall_f1(labels, probs, threshold)
    return BinaryMetrics(
        n_samples=int(labels.size),
        positive_rate=float(np.mean(labels)),
        roc_auc=roc_auc(labels, probs),
        accuracy=accuracy(labels, probs, threshold),
        precision=precision,
        recall=recall,
        f1=f1,
        brier_score=brier_score(labels, probs),
        confusion=confusion_matrix(labels, probs, threshold),
        threshold=float(threshold),
    )
