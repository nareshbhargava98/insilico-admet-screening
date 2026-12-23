"""End-to-end descriptor-based ADMET screening pipeline.

The pipeline trains one calibrated logistic-regression model per endpoint on
the bundled synthetic dataset, applies the published rule filters and the
configured alert rule book, and returns a per-compound result object that
carries the full additive explanation for every prediction.

Endpoint conventions
--------------------
``herg``
    Probability of elevated modelled hERG cardiotoxicity liability.
``hepatotoxicity``
    Probability of elevated modelled hepatotoxicity liability.
``bioavailability``
    Probability of **low** oral bioavailability, so that in all three cases a
    higher score means a higher liability.

Research and educational use only. The models are fitted to simulated data
and are not validated against experimental chemistry.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from admet_screening.alerts import AlertHit, StructuralAlertEngine
from admet_screening.dataset import load_dataset
from admet_screening.descriptors import FEATURE_NAMES, MolecularDescriptors
from admet_screening.explain import PredictionExplanation, explain_prediction
from admet_screening.metrics import BinaryMetrics, evaluate_binary
from admet_screening.model import (
    LogisticRegression,
    PlattCalibrator,
    StandardScaler,
    TrainingConfig,
    train_validation_split,
)
from admet_screening.rules import RuleResult, apply_all_rules
from admet_screening.synthetic_data import ENDPOINT_DESCRIPTIONS, ENDPOINTS

__all__ = [
    "ADMETScreener",
    "EndpointModel",
    "EndpointPrediction",
    "RISK_BANDS",
    "ScreeningResult",
    "risk_band",
]

#: Inclusive lower bounds for the qualitative risk bands.
RISK_BANDS: tuple[tuple[float, str], ...] = (
    (0.75, "very high"),
    (0.50, "high"),
    (0.25, "moderate"),
    (0.00, "low"),
)


def risk_band(probability: float) -> str:
    """Map a calibrated probability onto a coarse qualitative band."""
    for lower, label in RISK_BANDS:
        if probability >= lower:
            return label
    return "low"


@dataclass
class EndpointModel:
    """A fitted, calibrated model for one endpoint plus its validation metrics."""

    endpoint: str
    scaler: StandardScaler
    model: LogisticRegression
    calibrator: PlattCalibrator
    train_metrics: BinaryMetrics
    validation_metrics: BinaryMetrics
    description: str = ""

    def predict_proba(self, raw_features: np.ndarray) -> np.ndarray:
        """Return calibrated probabilities for raw (unstandardised) features."""
        matrix = np.atleast_2d(np.asarray(raw_features, dtype=np.float64))
        logits = self.model.decision_function(self.scaler.transform(matrix))
        return self.calibrator.transform(logits)

    def explain(self, raw_features: np.ndarray) -> PredictionExplanation:
        """Return the additive log-odds decomposition for one compound."""
        return explain_prediction(self.model, self.scaler, raw_features)

    def coefficients(self) -> dict[str, float]:
        """Return the standardised-space weight of each descriptor."""
        if self.model.weights_ is None:  # pragma: no cover - guarded by fit()
            raise RuntimeError("model is not fitted")
        return {
            name: float(weight)
            for name, weight in zip(FEATURE_NAMES, self.model.weights_, strict=True)
        }


@dataclass(frozen=True, slots=True)
class EndpointPrediction:
    """One calibrated endpoint prediction with its explanation."""

    endpoint: str
    probability: float
    band: str
    description: str
    alert_burden: float
    explanation: PredictionExplanation

    def to_dict(self) -> dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "probability": self.probability,
            "band": self.band,
            "description": self.description,
            "alert_burden": self.alert_burden,
            "explanation": self.explanation.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class ScreeningResult:
    """Complete screening outcome for a single compound."""

    compound: MolecularDescriptors
    predictions: dict[str, EndpointPrediction]
    rules: tuple[RuleResult, ...]
    alerts: tuple[AlertHit, ...] = field(default_factory=tuple)

    @property
    def composite_liability(self) -> float:
        """Mean of the endpoint liability probabilities."""
        return float(
            np.mean([p.probability for p in self.predictions.values()])
        )

    @property
    def rules_passed(self) -> bool:
        return all(rule.passed for rule in self.rules)

    @property
    def triage(self) -> str:
        """Coarse triage verdict combining model scores, rules and alerts."""
        high_alerts = sum(1 for hit in self.alerts if hit.severity == "high")
        worst = max((p.probability for p in self.predictions.values()), default=0.0)
        if worst >= 0.75 or high_alerts >= 2:
            return "deprioritise"
        if worst >= 0.50 or high_alerts >= 1 or not self.rules_passed:
            return "flag for review"
        return "progress"

    def to_dict(self) -> dict[str, Any]:
        return {
            "compound": self.compound.to_dict(),
            "composite_liability": self.composite_liability,
            "triage": self.triage,
            "rules_passed": self.rules_passed,
            "predictions": {k: v.to_dict() for k, v in self.predictions.items()},
            "rules": [rule.to_dict() for rule in self.rules],
            "alerts": [hit.to_dict() for hit in self.alerts],
        }


@dataclass
class ADMETScreener:
    """Train and apply the full screening stack."""

    endpoint_models: dict[str, EndpointModel]
    alert_engine: StructuralAlertEngine
    seed: int
    n_training_samples: int

    @classmethod
    def fit_default(
        cls,
        dataset_path: str | Path | None = None,
        alert_config: str | Path | None = None,
        config: TrainingConfig | None = None,
        validation_fraction: float = 0.25,
    ) -> "ADMETScreener":
        """Fit one calibrated model per endpoint on the synthetic dataset."""
        dataset = load_dataset(dataset_path)
        training_config = config or TrainingConfig()
        models: dict[str, EndpointModel] = {}

        for endpoint in ENDPOINTS:
            if endpoint not in dataset.labels:
                raise KeyError(f"dataset is missing labels for endpoint {endpoint!r}")
            models[endpoint] = _fit_endpoint(
                endpoint=endpoint,
                x=dataset.x,
                y=dataset.labels[endpoint].astype(np.float64),
                config=training_config,
                validation_fraction=validation_fraction,
            )

        return cls(
            endpoint_models=models,
            alert_engine=StructuralAlertEngine.from_file(alert_config),
            seed=training_config.seed,
            n_training_samples=dataset.n_samples,
        )

    def screen(self, compound: MolecularDescriptors) -> ScreeningResult:
        """Screen one compound."""
        features = compound.to_vector()
        hits = self.alert_engine.evaluate(compound)

        predictions: dict[str, EndpointPrediction] = {}
        for endpoint, endpoint_model in self.endpoint_models.items():
            probability = float(endpoint_model.predict_proba(features)[0])
            predictions[endpoint] = EndpointPrediction(
                endpoint=endpoint,
                probability=probability,
                band=risk_band(probability),
                description=endpoint_model.description,
                alert_burden=self.alert_engine.endpoint_burden(hits, endpoint),
                explanation=endpoint_model.explain(features),
            )

        return ScreeningResult(
            compound=compound,
            predictions=predictions,
            rules=apply_all_rules(compound),
            alerts=hits,
        )

    def screen_many(
        self, compounds: Iterable[MolecularDescriptors]
    ) -> list[ScreeningResult]:
        """Screen an iterable of compounds, preserving input order."""
        return [self.screen(compound) for compound in compounds]

    def screen_records(
        self, records: Sequence[Mapping[str, Any]]
    ) -> list[ScreeningResult]:
        """Screen plain mappings of descriptors (for example parsed JSON)."""
        return self.screen_many(
            MolecularDescriptors.from_mapping(record) for record in records
        )

    def validation_summary(self) -> dict[str, dict[str, Any]]:
        """Return the validation metric panel for every endpoint."""
        return {
            endpoint: asdict(model.validation_metrics)
            for endpoint, model in self.endpoint_models.items()
        }


def _fit_endpoint(
    endpoint: str,
    x: np.ndarray,
    y: np.ndarray,
    config: TrainingConfig,
    validation_fraction: float,
) -> EndpointModel:
    """Standardise, split, fit, calibrate and evaluate one endpoint."""
    x_train, y_train, x_val, y_val = train_validation_split(
        x, y, validation_fraction=validation_fraction, seed=config.seed
    )

    scaler = StandardScaler().fit(x_train)
    z_train = scaler.transform(x_train)
    z_val = scaler.transform(x_val)

    model = LogisticRegression(config=config).fit(z_train, y_train)

    calibrator = PlattCalibrator().fit(model.decision_function(z_val), y_val)

    train_probs = calibrator.transform(model.decision_function(z_train))
    val_probs = calibrator.transform(model.decision_function(z_val))

    return EndpointModel(
        endpoint=endpoint,
        scaler=scaler,
        model=model,
        calibrator=calibrator,
        train_metrics=evaluate_binary(y_train, train_probs),
        validation_metrics=evaluate_binary(y_val, val_probs),
        description=ENDPOINT_DESCRIPTIONS.get(endpoint, ""),
    )
