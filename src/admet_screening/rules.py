"""Openly published descriptor-based developability filters.

Two filters are implemented directly from their published numeric criteria:

Lipinski rule of five
    Lipinski, Lombardo, Dominy and Feeney (1997/2001),
    *Advanced Drug Delivery Reviews* 46, 3-26. Poor absorption is more likely
    when two or more of the following hold: molecular weight above 500 Da,
    cLogP above 5, more than 5 hydrogen-bond donors, more than 10 hydrogen-bond
    acceptors.

Veber oral bioavailability rules
    Veber, Johnson, Cheng, Smith, Ward and Kopple (2002),
    *Journal of Medicinal Chemistry* 45, 2615-2623. Good oral bioavailability
    is associated with 10 or fewer rotatable bonds and a polar surface area of
    140 square angstroms or less.

Only the numeric thresholds are reproduced; all explanatory text here is
original.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from admet_screening.descriptors import MolecularDescriptors

__all__ = [
    "RuleResult",
    "RuleViolation",
    "apply_all_rules",
    "lipinski_rule_of_five",
    "veber_rules",
]


@dataclass(frozen=True, slots=True)
class RuleViolation:
    """One breached criterion within a rule set."""

    criterion: str
    observed: float
    threshold: float
    comparison: str

    def describe(self) -> str:
        return (
            f"{self.criterion} = {self.observed:.2f} "
            f"({self.comparison} {self.threshold:g})"
        )


@dataclass(frozen=True, slots=True)
class RuleResult:
    """Outcome of applying a named rule set to one compound."""

    rule_set: str
    passed: bool
    n_violations: int
    violations: tuple[RuleViolation, ...] = field(default_factory=tuple)
    reference: str = ""

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["violations"] = [asdict(v) for v in self.violations]
        return payload


def lipinski_rule_of_five(
    descriptors: MolecularDescriptors, max_violations: int = 1
) -> RuleResult:
    """Apply the rule of five.

    A compound *passes* when the number of breached criteria does not exceed
    ``max_violations`` (one by convention, since the original formulation
    flags compounds violating two or more criteria).
    """
    checks = (
        ("molecular_weight", descriptors.molecular_weight, 500.0),
        ("clogp", descriptors.clogp, 5.0),
        ("hbd", descriptors.hbd, 5.0),
        ("hba", descriptors.hba, 10.0),
    )
    violations = tuple(
        RuleViolation(criterion=name, observed=float(value), threshold=limit, comparison=">")
        for name, value, limit in checks
        if float(value) > limit
    )
    return RuleResult(
        rule_set="lipinski_rule_of_five",
        passed=len(violations) <= max_violations,
        n_violations=len(violations),
        violations=violations,
        reference="Lipinski et al., Adv. Drug Deliv. Rev. 46 (2001) 3-26",
    )


def veber_rules(descriptors: MolecularDescriptors) -> RuleResult:
    """Apply the Veber oral bioavailability criteria (no violations allowed)."""
    checks = (
        ("rotatable_bonds", descriptors.rotatable_bonds, 10.0),
        ("tpsa", descriptors.tpsa, 140.0),
    )
    violations = tuple(
        RuleViolation(criterion=name, observed=float(value), threshold=limit, comparison=">")
        for name, value, limit in checks
        if float(value) > limit
    )
    return RuleResult(
        rule_set="veber_rules",
        passed=not violations,
        n_violations=len(violations),
        violations=violations,
        reference="Veber et al., J. Med. Chem. 45 (2002) 2615-2623",
    )


def apply_all_rules(descriptors: MolecularDescriptors) -> tuple[RuleResult, ...]:
    """Apply every bundled rule set and return the results in a fixed order."""
    return (lipinski_rule_of_five(descriptors), veber_rules(descriptors))
