"""Per-feature explanation of a logistic-regression prediction.

For a linear model on standardised inputs the logit decomposes exactly:

``logit(p) = b + sum_i w_i * z_i``   with   ``z_i = (x_i - mean_i) / scale_i``

Each term ``w_i * z_i`` is therefore the signed, additive contribution of
feature ``i`` to the decision score for that specific compound, expressed in
log-odds units. This is the exact additive attribution of a linear model and
coincides with the Shapley value of a linear model with independent features
(Lundberg and Lee, 2017, *A unified approach to interpreting model
predictions*).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from admet_screening.descriptors import FEATURE_NAMES
from admet_screening.model import LogisticRegression, StandardScaler

__all__ = ["FeatureContribution", "PredictionExplanation", "explain_prediction"]


@dataclass(frozen=True, slots=True)
class FeatureContribution:
    """Signed contribution of one descriptor, in log-odds units."""

    feature: str
    value: float
    standardised_value: float
    weight: float
    contribution: float

    @property
    def direction(self) -> str:
        if self.contribution > 0:
            return "increases risk"
        if self.contribution < 0:
            return "decreases risk"
        return "neutral"

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["direction"] = self.direction
        return payload


@dataclass(frozen=True, slots=True)
class PredictionExplanation:
    """Full additive decomposition of a single prediction."""

    baseline_logit: float
    total_logit: float
    contributions: tuple[FeatureContribution, ...]

    def top(self, k: int = 3) -> tuple[FeatureContribution, ...]:
        """Return the ``k`` contributions with the largest absolute magnitude."""
        ordered = sorted(self.contributions, key=lambda c: abs(c.contribution), reverse=True)
        return tuple(ordered[:k])

    def to_dict(self) -> dict[str, object]:
        return {
            "baseline_logit": self.baseline_logit,
            "total_logit": self.total_logit,
            "contributions": [c.to_dict() for c in self.contributions],
        }


def explain_prediction(
    model: LogisticRegression,
    scaler: StandardScaler,
    raw_features: np.ndarray,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
) -> PredictionExplanation:
    """Decompose one prediction into per-feature log-odds contributions.

    The returned contributions plus ``baseline_logit`` reconstruct the model
    logit exactly, which is asserted in the test suite.
    """
    if model.weights_ is None:
        raise RuntimeError("model must be fitted before explanation")

    raw = np.asarray(raw_features, dtype=np.float64).ravel()
    if raw.size != len(feature_names):
        raise ValueError(
            f"expected {len(feature_names)} features, received {raw.size}"
        )

    standardised = scaler.transform(raw.reshape(1, -1)).ravel()
    weights = model.weights_
    terms = weights * standardised

    contributions = tuple(
        FeatureContribution(
            feature=name,
            value=float(raw[i]),
            standardised_value=float(standardised[i]),
            weight=float(weights[i]),
            contribution=float(terms[i]),
        )
        for i, name in enumerate(feature_names)
    )
    return PredictionExplanation(
        baseline_logit=float(model.intercept_),
        total_logit=float(model.intercept_ + terms.sum()),
        contributions=contributions,
    )
