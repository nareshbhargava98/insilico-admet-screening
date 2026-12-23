"""End-to-end tests for the screening pipeline, dataset and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from admet_screening.cli import DEFAULT_COMPOUNDS, main
from admet_screening.dataset import load_dataset
from admet_screening.descriptors import FEATURE_NAMES, MolecularDescriptors
from admet_screening.pipeline import ADMETScreener, risk_band
from admet_screening.synthetic_data import ENDPOINTS, generate_dataset


@pytest.fixture(scope="module")
def screener() -> ADMETScreener:
    return ADMETScreener.fit_default()


def make(**overrides: object) -> MolecularDescriptors:
    base: dict[str, object] = {
        "name": "probe",
        "molecular_weight": 360.0,
        "clogp": 2.5,
        "tpsa": 85.0,
        "hbd": 2.0,
        "hba": 5.0,
        "rotatable_bonds": 5.0,
        "aromatic_rings": 2.0,
        "basic_pka": 6.0,
    }
    base.update(overrides)
    return MolecularDescriptors(**base)  # type: ignore[arg-type]


def test_synthetic_data_generation_is_seed_deterministic() -> None:
    first = generate_dataset(n_samples=120, seed=123)
    second = generate_dataset(n_samples=120, seed=123)
    different = generate_dataset(n_samples=120, seed=124)

    assert (first.x == second.x).all()
    assert (first.labels["herg"] == second.labels["herg"]).all()
    assert not (first.x == different.x).all()


def test_bundled_dataset_matches_the_descriptor_contract() -> None:
    dataset = load_dataset()
    assert dataset.feature_names == FEATURE_NAMES
    assert dataset.n_samples >= 200
    for endpoint in ENDPOINTS:
        labels = dataset.labels[endpoint]
        assert set(labels.tolist()) <= {0, 1}
        # Each endpoint must contain both classes to be learnable.
        assert 0 < labels.sum() < labels.size


def test_bundled_dataset_is_labelled_as_synthetic() -> None:
    from admet_screening.synthetic_data import DEFAULT_DATASET_PATH

    payload = json.loads(DEFAULT_DATASET_PATH.read_text(encoding="utf-8"))
    assert "SYNTHETIC" in payload["provenance"].upper()
    assert "simulated" in payload["warning"].lower()


def test_every_endpoint_learns_a_useful_ranking(screener: ADMETScreener) -> None:
    for endpoint, model in screener.endpoint_models.items():
        assert model.validation_metrics.roc_auc > 0.75, endpoint
        assert model.validation_metrics.brier_score < 0.25, endpoint


def test_calibrated_probabilities_track_observed_event_rate(
    screener: ADMETScreener,
) -> None:
    for model in screener.endpoint_models.values():
        metrics = model.validation_metrics
        # A calibrated model cannot beat the no-skill Brier score of the base rate.
        no_skill = metrics.positive_rate * (1.0 - metrics.positive_rate)
        assert metrics.brier_score <= no_skill + 1e-9


def test_herg_score_increases_with_lipophilic_basicity(
    screener: ADMETScreener,
) -> None:
    low = screener.screen(make(name="low", clogp=1.0, basic_pka=0.0))
    high = screener.screen(make(name="high", clogp=5.5, basic_pka=9.5))
    assert (
        high.predictions["herg"].probability > low.predictions["herg"].probability
    )


def test_low_bioavailability_score_increases_with_polarity_and_flexibility(
    screener: ADMETScreener,
) -> None:
    compact = screener.screen(make(name="compact", tpsa=60.0, rotatable_bonds=3.0, hbd=1.0))
    sprawling = screener.screen(
        make(name="sprawling", tpsa=170.0, rotatable_bonds=15.0, hbd=7.0)
    )
    assert (
        sprawling.predictions["bioavailability"].probability
        > compact.predictions["bioavailability"].probability
    )


def test_probabilities_are_bounded_and_explanations_are_complete(
    screener: ADMETScreener,
) -> None:
    result = screener.screen(make())
    assert set(result.predictions) == set(ENDPOINTS)
    for prediction in result.predictions.values():
        assert 0.0 <= prediction.probability <= 1.0
        assert prediction.band == risk_band(prediction.probability)
        assert len(prediction.explanation.contributions) == len(FEATURE_NAMES)
    assert 0.0 <= result.composite_liability <= 1.0
    assert result.triage in {"progress", "flag for review", "deprioritise"}


def test_rule_failure_prevents_a_clean_progress_verdict(
    screener: ADMETScreener,
) -> None:
    offender = screener.screen(
        make(name="bulky", molecular_weight=900.0, clogp=6.5, hbd=8.0, hba=15.0)
    )
    assert not offender.rules_passed
    assert offender.triage != "progress"


def test_pipeline_is_reproducible_across_independent_fits() -> None:
    first = ADMETScreener.fit_default()
    second = ADMETScreener.fit_default()
    probe = make(name="repro")
    for endpoint in ENDPOINTS:
        assert first.screen(probe).predictions[endpoint].probability == pytest.approx(
            second.screen(probe).predictions[endpoint].probability
        )


def test_result_serialises_to_json(screener: ADMETScreener) -> None:
    payload = screener.screen(make(structural_flags=("nitroaromatic",))).to_dict()
    text = json.dumps(payload)
    assert "nitroaromatic" in text
    assert payload["compound"]["name"] == "probe"


def test_cli_text_report_runs_on_the_bundled_demo_set(capsys) -> None:
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "TRIAGE SUMMARY" in out
    assert "DISCLAIMER" in out
    assert "DEMO-001-small-polar" in out


def test_cli_json_output_is_machine_readable(tmp_path: Path) -> None:
    target = tmp_path / "report.json"
    assert main(["--format", "json", "--out", str(target)]) == 0

    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["training"]["data_provenance"] == "SYNTHETIC"
    assert set(payload["validation"]) == set(ENDPOINTS)
    assert len(payload["results"]) == 5
    assert "disclaimer" in payload


def test_bundled_demo_input_file_is_valid() -> None:
    payload = json.loads(DEFAULT_COMPOUNDS.read_text(encoding="utf-8"))
    for record in payload["compounds"]:
        MolecularDescriptors.from_mapping(record)
