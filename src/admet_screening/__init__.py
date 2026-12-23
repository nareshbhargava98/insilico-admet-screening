"""Descriptor-based in-silico ADMET and safety liability screening.

The package implements a small, fully transparent screening stack:

* :mod:`admet_screening.descriptors` - the numeric descriptor contract.
* :mod:`admet_screening.model` - logistic regression trained by gradient
  descent in NumPy, with standardisation, L2 regularisation and Platt
  calibration.
* :mod:`admet_screening.metrics` - ROC-AUC, accuracy, precision, recall,
  Brier score and confusion matrix, implemented from their definitions.
* :mod:`admet_screening.rules` - Lipinski rule-of-five and Veber filters.
* :mod:`admet_screening.alerts` - configurable structural-alert framework.
* :mod:`admet_screening.explain` - per-feature contribution reporting.
* :mod:`admet_screening.pipeline` - the end-to-end screening pipeline.

All bundled training data is synthetic and seeded. Research and educational
use only; not validated for clinical or regulatory use.
"""

from admet_screening.alerts import AlertHit, StructuralAlertEngine
from admet_screening.descriptors import FEATURE_NAMES, MolecularDescriptors
from admet_screening.explain import FeatureContribution, explain_prediction
from admet_screening.metrics import (
    BinaryMetrics,
    accuracy,
    brier_score,
    confusion_matrix,
    evaluate_binary,
    precision_recall_f1,
    roc_auc,
)
from admet_screening.model import LogisticRegression, StandardScaler, TrainingConfig
from admet_screening.pipeline import (
    ADMETScreener,
    EndpointPrediction,
    ScreeningResult,
)
from admet_screening.rules import RuleResult, lipinski_rule_of_five, veber_rules

__version__ = "0.1.0"

__all__ = [
    "ADMETScreener",
    "AlertHit",
    "BinaryMetrics",
    "EndpointPrediction",
    "FEATURE_NAMES",
    "FeatureContribution",
    "LogisticRegression",
    "MolecularDescriptors",
    "RuleResult",
    "ScreeningResult",
    "StandardScaler",
    "StructuralAlertEngine",
    "TrainingConfig",
    "accuracy",
    "brier_score",
    "confusion_matrix",
    "evaluate_binary",
    "explain_prediction",
    "lipinski_rule_of_five",
    "precision_recall_f1",
    "roc_auc",
    "veber_rules",
    "__version__",
]
