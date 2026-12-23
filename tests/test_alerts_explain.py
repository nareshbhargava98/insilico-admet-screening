"""Tests for the configurable alert framework and the explanation layer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from admet_screening.alerts import (
    DEFAULT_ALERT_CONFIG,
    AlertDefinition,
    DescriptorCondition,
    StructuralAlertEngine,
)
from admet_screening.descriptors import MolecularDescriptors
from admet_screening.explain import explain_prediction
from admet_screening.model import LogisticRegression, StandardScaler, TrainingConfig


def make(**overrides: object) -> MolecularDescriptors:
    base: dict[str, object] = {
        "name": "test",
        "molecular_weight": 350.0,
        "clogp": 2.5,
        "tpsa": 80.0,
        "hbd": 2.0,
        "hba": 5.0,
        "rotatable_bonds": 5.0,
        "aromatic_rings": 2.0,
        "basic_pka": 7.0,
    }
    base.update(overrides)
    return MolecularDescriptors(**base)  # type: ignore[arg-type]


def test_bundled_rule_book_loads_with_unique_ids() -> None:
    engine = StructuralAlertEngine.from_file()
    ids = [alert.id for alert in engine.alerts]
    assert len(ids) == len(set(ids))
    assert len(ids) >= 5


def test_lipophilic_base_alert_fires_only_when_both_conditions_hold() -> None:
    engine = StructuralAlertEngine.from_file()

    risky = engine.evaluate(make(clogp=4.2, basic_pka=9.5, tpsa=80.0))
    assert "lipophilic_base_cation_risk" in {hit.alert_id for hit in risky}

    polar_base = engine.evaluate(make(clogp=1.0, basic_pka=9.5))
    assert "lipophilic_base_cation_risk" not in {hit.alert_id for hit in polar_base}

    neutral_greasy = engine.evaluate(make(clogp=4.2, basic_pka=0.0, tpsa=80.0))
    assert "lipophilic_base_cation_risk" not in {
        hit.alert_id for hit in neutral_greasy
    }


def test_flag_based_alert_requires_a_declared_flag() -> None:
    engine = StructuralAlertEngine.from_file()
    assert not any(
        hit.alert_id == "user_flag_nitroaromatic" for hit in engine.evaluate(make())
    )
    hits = engine.evaluate(make(structural_flags=("nitroaromatic",)))
    nitro = [hit for hit in hits if hit.alert_id == "user_flag_nitroaromatic"]
    assert len(nitro) == 1
    assert nitro[0].severity == "high"
    assert "nitroaromatic" in nitro[0].reasons[0]


def test_burden_sums_severity_weights_and_respects_endpoints() -> None:
    engine = StructuralAlertEngine.from_file()
    hits = engine.evaluate(
        make(clogp=5.0, basic_pka=9.0, tpsa=40.0, aromatic_rings=5.0)
    )
    assert engine.burden(hits) == pytest.approx(sum(hit.weight for hit in hits))
    herg_burden = engine.endpoint_burden(hits, "herg")
    assert herg_burden == pytest.approx(
        sum(hit.weight for hit in hits if "herg" in hit.endpoints)
    )
    assert herg_burden <= engine.burden(hits)


def test_custom_rule_book_can_be_supplied_from_disk(tmp_path: Path) -> None:
    config = {
        "name": "custom",
        "alerts": [
            {
                "id": "heavy_only",
                "title": "Heavy molecule",
                "description": "Illustrative single-condition alert.",
                "severity": "low",
                "endpoints": ["bioavailability"],
                "descriptor_conditions": [
                    {"feature": "molecular_weight", "operator": "gt", "value": 400.0}
                ],
            }
        ],
    }
    path = tmp_path / "alerts.json"
    path.write_text(json.dumps(config), encoding="utf-8")

    engine = StructuralAlertEngine.from_file(path)
    assert len(engine.alerts) == 1
    assert engine.evaluate(make(molecular_weight=500.0))[0].alert_id == "heavy_only"
    assert engine.evaluate(make(molecular_weight=300.0)) == ()


def test_malformed_alert_definitions_are_rejected() -> None:
    with pytest.raises(ValueError):
        DescriptorCondition(feature="not_a_descriptor", operator="gt", value=1.0)
    with pytest.raises(ValueError):
        DescriptorCondition(feature="clogp", operator="approximately", value=1.0)
    with pytest.raises(ValueError):
        AlertDefinition(id="empty", title="t", description="d")
    with pytest.raises(FileNotFoundError):
        StructuralAlertEngine.from_file("does-not-exist.json")


def test_default_rule_book_path_is_packaged() -> None:
    assert DEFAULT_ALERT_CONFIG.is_file()


def test_explanation_is_exactly_additive() -> None:
    rng = np.random.default_rng(4)
    x = rng.normal(loc=10.0, scale=3.0, size=(300, 8))
    y = (x[:, 1] + 0.5 * x[:, 2] > 15.0).astype(np.float64)

    scaler = StandardScaler().fit(x)
    model = LogisticRegression(config=TrainingConfig(n_iterations=800)).fit(
        scaler.transform(x), y
    )

    probe = x[0]
    explanation = explain_prediction(model, scaler, probe)
    reconstructed = explanation.baseline_logit + sum(
        c.contribution for c in explanation.contributions
    )
    expected = float(model.decision_function(scaler.transform(probe.reshape(1, -1)))[0])

    assert reconstructed == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert explanation.total_logit == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert len(explanation.contributions) == 8
    assert len(explanation.top(3)) == 3
    assert abs(explanation.top(3)[0].contribution) >= abs(
        explanation.top(3)[1].contribution
    )
