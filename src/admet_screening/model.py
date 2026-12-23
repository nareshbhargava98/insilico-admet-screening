"""A small NumPy-only supervised learning layer.

Contents
--------
``StandardScaler``
    Zero-mean / unit-variance feature standardisation.
``LogisticRegression``
    Binary logistic regression fitted by full-batch gradient descent on the
    mean cross-entropy loss with L2 (ridge) regularisation on the weights but
    not the intercept. The model is the standard generalised linear model of
    Cox (1958), *The regression analysis of binary sequences*.
``PlattCalibrator``
    Probability calibration by fitting a one-dimensional logistic model to
    held-out decision scores, following Platt (1999), *Probabilistic outputs
    for support vector machines*.
``train_validation_split``
    Seeded, optionally stratified split.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "LogisticRegression",
    "PlattCalibrator",
    "StandardScaler",
    "TrainingConfig",
    "sigmoid",
    "train_validation_split",
]

_EPS = 1e-12


def sigmoid(z: np.ndarray | float) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr)
    positive = z_arr >= 0.0
    out[positive] = 1.0 / (1.0 + np.exp(-z_arr[positive]))
    exp_z = np.exp(z_arr[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


@dataclass
class StandardScaler:
    """Standardise features to zero mean and unit variance.

    Columns with (near) zero variance are left unscaled to avoid dividing by
    a vanishing standard deviation.
    """

    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "StandardScaler":
        matrix = np.asarray(x, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError("expected a 2-D design matrix")
        self.mean_ = matrix.mean(axis=0)
        scale = matrix.std(axis=0)
        scale[scale < 1e-9] = 1.0
        self.scale_ = scale
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("StandardScaler must be fitted before transform")
        matrix = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if matrix.shape[1] != self.mean_.size:
            raise ValueError(
                f"expected {self.mean_.size} features, received {matrix.shape[1]}"
            )
        return (matrix - self.mean_) / self.scale_

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Hyper-parameters for :meth:`LogisticRegression.fit`."""

    learning_rate: float = 0.2
    n_iterations: int = 4000
    l2: float = 1e-3
    tolerance: float = 1e-9
    seed: int = 20260101

    def __post_init__(self) -> None:
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.n_iterations <= 0:
            raise ValueError("n_iterations must be positive")
        if self.l2 < 0.0:
            raise ValueError("l2 must be non-negative")


@dataclass
class LogisticRegression:
    """Binary logistic regression trained by full-batch gradient descent."""

    config: TrainingConfig = field(default_factory=TrainingConfig)
    weights_: np.ndarray | None = None
    intercept_: float = 0.0
    loss_history_: list[float] = field(default_factory=list)
    n_iter_: int = 0

    @property
    def is_fitted(self) -> bool:
        return self.weights_ is not None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        """Minimise mean cross-entropy plus ``l2 * ||w||^2 / 2``."""
        matrix = np.atleast_2d(np.asarray(x, dtype=np.float64))
        labels = np.asarray(y, dtype=np.float64).ravel()
        if matrix.shape[0] != labels.size:
            raise ValueError("x and y must have matching first dimensions")
        if not np.all(np.isin(labels, (0.0, 1.0))):
            raise ValueError("labels must be 0 or 1")

        n_samples, n_features = matrix.shape
        rng = np.random.default_rng(self.config.seed)
        weights = rng.normal(0.0, 0.01, size=n_features)
        intercept = 0.0
        history: list[float] = []
        previous_loss = np.inf
        iterations = 0

        for iterations in range(1, self.config.n_iterations + 1):
            logits = matrix @ weights + intercept
            probs = sigmoid(logits)
            residual = probs - labels

            grad_w = matrix.T @ residual / n_samples + self.config.l2 * weights
            grad_b = float(np.sum(residual) / n_samples)

            weights -= self.config.learning_rate * grad_w
            intercept -= self.config.learning_rate * grad_b

            loss = self._loss(matrix, labels, weights, intercept)
            history.append(loss)
            if abs(previous_loss - loss) < self.config.tolerance:
                break
            previous_loss = loss

        self.weights_ = weights
        self.intercept_ = float(intercept)
        self.loss_history_ = history
        self.n_iter_ = iterations
        return self

    def _loss(
        self,
        matrix: np.ndarray,
        labels: np.ndarray,
        weights: np.ndarray,
        intercept: float,
    ) -> float:
        probs = np.clip(sigmoid(matrix @ weights + intercept), _EPS, 1.0 - _EPS)
        cross_entropy = -np.mean(
            labels * np.log(probs) + (1.0 - labels) * np.log(1.0 - probs)
        )
        penalty = 0.5 * self.config.l2 * float(weights @ weights)
        return float(cross_entropy + penalty)

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        """Return the linear logit ``X @ w + b``."""
        if self.weights_ is None:
            raise RuntimeError("model must be fitted before prediction")
        matrix = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if matrix.shape[1] != self.weights_.size:
            raise ValueError(
                f"expected {self.weights_.size} features, received {matrix.shape[1]}"
            )
        return matrix @ self.weights_ + self.intercept_

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Return ``P(y = 1 | x)``."""
        return sigmoid(self.decision_function(x))

    def predict(self, x: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Return hard 0/1 predictions at ``threshold``."""
        return (self.predict_proba(x) >= threshold).astype(np.int64)


@dataclass
class PlattCalibrator:
    """Map raw logits to calibrated probabilities via ``sigmoid(a * z + b)``.

    Fitted by gradient descent on held-out data so that the reported
    probabilities reflect observed event frequencies rather than the raw,
    often over-confident, decision scores.
    """

    slope_: float = 1.0
    bias_: float = 0.0
    learning_rate: float = 0.5
    n_iterations: int = 2000

    def fit(self, logits: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        z = np.asarray(logits, dtype=np.float64).ravel()
        labels = np.asarray(y, dtype=np.float64).ravel()
        if z.size != labels.size:
            raise ValueError("logits and labels must have the same length")

        # Smoothed targets guard against separable held-out folds.
        n_pos = float(np.sum(labels == 1.0))
        n_neg = float(np.sum(labels == 0.0))
        hi = (n_pos + 1.0) / (n_pos + 2.0) if n_pos else 0.5
        lo = 1.0 / (n_neg + 2.0) if n_neg else 0.5
        targets = np.where(labels == 1.0, hi, lo)

        slope, bias = 1.0, 0.0
        for _ in range(self.n_iterations):
            probs = sigmoid(slope * z + bias)
            residual = probs - targets
            slope -= self.learning_rate * float(np.mean(residual * z))
            bias -= self.learning_rate * float(np.mean(residual))

        self.slope_ = float(slope)
        self.bias_ = float(bias)
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        z = np.asarray(logits, dtype=np.float64)
        return sigmoid(self.slope_ * z + self.bias_)


def train_validation_split(
    x: np.ndarray,
    y: np.ndarray,
    validation_fraction: float = 0.25,
    seed: int = 20260101,
    stratify: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Seeded split returning ``(x_train, y_train, x_val, y_val)``."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must lie in (0, 1)")
    matrix = np.atleast_2d(np.asarray(x, dtype=np.float64))
    labels = np.asarray(y, dtype=np.float64).ravel()
    if matrix.shape[0] != labels.size:
        raise ValueError("x and y must have matching first dimensions")

    rng = np.random.default_rng(seed)
    val_index: list[np.ndarray] = []
    train_index: list[np.ndarray] = []

    groups = [np.flatnonzero(labels == c) for c in (0.0, 1.0)] if stratify else [
        np.arange(labels.size)
    ]
    for group in groups:
        shuffled = rng.permutation(group)
        n_val = max(1, int(round(validation_fraction * shuffled.size)))
        n_val = min(n_val, max(shuffled.size - 1, 0))
        val_index.append(shuffled[:n_val])
        train_index.append(shuffled[n_val:])

    val_idx = np.sort(np.concatenate(val_index))
    train_idx = np.sort(np.concatenate(train_index))
    return matrix[train_idx], labels[train_idx], matrix[val_idx], labels[val_idx]
