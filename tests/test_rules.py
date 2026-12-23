"""Known-answer tests for the published descriptor rule filters."""

from __future__ import annotations

import pytest

from admet_screening.descriptors import MolecularDescriptors
from admet_screening.rules import lipinski_rule_of_five, veber_rules


def make(**overrides: float) -> MolecularDescriptors:
    base = {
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


def test_compliant_lead_passes_both_rule_sets() -> None:
    compound = make()
    assert lipinski_rule_of_five(compound).n_violations == 0
    assert lipinski_rule_of_five(compound).passed
    assert veber_rules(compound).passed


def test_lipinski_tolerates_exactly_one_violation() -> None:
    result = lipinski_rule_of_five(make(molecular_weight=620.0))
    assert result.n_violations == 1
    assert result.passed
    assert result.violations[0].criterion == "molecular_weight"


def test_lipinski_fails_on_two_or_more_violations() -> None:
    result = lipinski_rule_of_five(make(molecular_weight=620.0, clogp=6.3))
    assert result.n_violations == 2
    assert not result.passed
    assert {v.criterion for v in result.violations} == {"molecular_weight", "clogp"}


def test_lipinski_thresholds_are_strict_inequalities() -> None:
    boundary = make(molecular_weight=500.0, clogp=5.0, hbd=5.0, hba=10.0)
    assert lipinski_rule_of_five(boundary).n_violations == 0

    just_over = make(molecular_weight=500.1, clogp=5.1, hbd=6.0, hba=11.0)
    assert lipinski_rule_of_five(just_over).n_violations == 4


def test_veber_flags_flexibility_and_polarity_independently() -> None:
    flexible = veber_rules(make(rotatable_bonds=14.0))
    assert not flexible.passed
    assert [v.criterion for v in flexible.violations] == ["rotatable_bonds"]

    polar = veber_rules(make(tpsa=165.0))
    assert not polar.passed
    assert [v.criterion for v in polar.violations] == ["tpsa"]

    boundary = veber_rules(make(rotatable_bonds=10.0, tpsa=140.0))
    assert boundary.passed


def test_descriptor_validation_rejects_impossible_values() -> None:
    with pytest.raises(ValueError):
        make(molecular_weight=-5.0)
    with pytest.raises(ValueError):
        make(tpsa=float("nan"))


def test_from_mapping_treats_missing_basic_pka_as_non_basic() -> None:
    compound = MolecularDescriptors.from_mapping(
        {
            "name": "no-base",
            "molecular_weight": 300.0,
            "clogp": 1.0,
            "tpsa": 60.0,
            "hbd": 1,
            "hba": 3,
            "rotatable_bonds": 3,
            "aromatic_rings": 1,
        }
    )
    assert compound.basic_pka == pytest.approx(0.0)
    assert compound.to_vector().shape == (8,)
