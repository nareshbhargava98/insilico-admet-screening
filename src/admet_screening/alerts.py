"""Configurable structural and physicochemical alert framework.

Alerts are *data*, not code: they live in a JSON (or optionally YAML)
document whose schema is documented below, so a project can swap in its own
rule book without touching the implementation.

Alert schema
------------
``id``
    Stable identifier.
``title`` / ``description``
    Human-readable summary shown in reports.
``severity``
    ``"low"``, ``"medium"`` or ``"high"``; mapped to a numeric weight.
``endpoints``
    Optional list of endpoints the alert is relevant to.
``descriptor_conditions``
    List of ``{feature, operator, value}`` objects, all of which must hold.
    Supported operators: ``gt``, ``ge``, ``lt``, ``le``, ``eq``.
``any_flags``
    Optional list of free-text flags; the alert fires when the compound
    declares at least one of them in ``structural_flags``.

The bundled rule book contains only generic, originally written chemistry
descriptions. It is illustrative and is not a curated commercial alert set.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from admet_screening.config_io import load_config
from admet_screening.descriptors import FEATURE_NAMES, MolecularDescriptors

DEFAULT_ALERT_CONFIG = Path(__file__).parent / "config" / "structural_alerts.json"

SEVERITY_WEIGHTS: dict[str, float] = {"low": 0.25, "medium": 0.5, "high": 1.0}

_OPERATORS: dict[str, Callable[[float, float], bool]] = {
    "gt": lambda a, b: a > b,
    "ge": lambda a, b: a >= b,
    "lt": lambda a, b: a < b,
    "le": lambda a, b: a <= b,
    "eq": lambda a, b: a == b,
}

__all__ = [
    "DEFAULT_ALERT_CONFIG",
    "SEVERITY_WEIGHTS",
    "AlertDefinition",
    "AlertHit",
    "DescriptorCondition",
    "StructuralAlertEngine",
]


@dataclass(frozen=True, slots=True)
class DescriptorCondition:
    """A single numeric predicate on one descriptor."""

    feature: str
    operator: str
    value: float

    def __post_init__(self) -> None:
        if self.feature not in FEATURE_NAMES:
            raise ValueError(f"unknown descriptor {self.feature!r}")
        if self.operator not in _OPERATORS:
            raise ValueError(f"unsupported operator {self.operator!r}")

    def holds_for(self, descriptors: MolecularDescriptors) -> bool:
        observed = float(getattr(descriptors, self.feature))
        return _OPERATORS[self.operator](observed, float(self.value))

    def describe(self, descriptors: MolecularDescriptors) -> str:
        observed = float(getattr(descriptors, self.feature))
        return f"{self.feature}={observed:.2f} {self.operator} {float(self.value):g}"


@dataclass(frozen=True, slots=True)
class AlertDefinition:
    """One configured alert."""

    id: str
    title: str
    description: str
    severity: str = "medium"
    endpoints: tuple[str, ...] = ()
    descriptor_conditions: tuple[DescriptorCondition, ...] = ()
    any_flags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.severity not in SEVERITY_WEIGHTS:
            raise ValueError(f"unknown severity {self.severity!r} for alert {self.id!r}")
        if not self.descriptor_conditions and not self.any_flags:
            raise ValueError(
                f"alert {self.id!r} must define descriptor_conditions or any_flags"
            )

    @property
    def weight(self) -> float:
        return SEVERITY_WEIGHTS[self.severity]

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "AlertDefinition":
        conditions = tuple(
            DescriptorCondition(
                feature=str(item["feature"]),
                operator=str(item["operator"]),
                value=float(item["value"]),
            )
            for item in data.get("descriptor_conditions", ()) or ()
        )
        return cls(
            id=str(data["id"]),
            title=str(data.get("title", data["id"])),
            description=str(data.get("description", "")),
            severity=str(data.get("severity", "medium")),
            endpoints=tuple(str(e) for e in data.get("endpoints", ()) or ()),
            descriptor_conditions=conditions,
            any_flags=tuple(str(f) for f in data.get("any_flags", ()) or ()),
        )

    def evaluate(self, descriptors: MolecularDescriptors) -> "AlertHit | None":
        """Return an :class:`AlertHit` when the alert fires, else ``None``."""
        reasons: list[str] = []

        if self.descriptor_conditions:
            if not all(c.holds_for(descriptors) for c in self.descriptor_conditions):
                return None
            reasons.extend(c.describe(descriptors) for c in self.descriptor_conditions)

        if self.any_flags:
            declared = set(descriptors.structural_flags)
            matched = sorted(declared.intersection(self.any_flags))
            if not matched:
                return None
            reasons.append("declared flags: " + ", ".join(matched))

        return AlertHit(
            alert_id=self.id,
            title=self.title,
            description=self.description,
            severity=self.severity,
            weight=self.weight,
            endpoints=self.endpoints,
            reasons=tuple(reasons),
        )


@dataclass(frozen=True, slots=True)
class AlertHit:
    """A fired alert with the evidence that triggered it."""

    alert_id: str
    title: str
    description: str
    severity: str
    weight: float
    endpoints: tuple[str, ...] = ()
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["endpoints"] = list(self.endpoints)
        payload["reasons"] = list(self.reasons)
        return payload


@dataclass
class StructuralAlertEngine:
    """Evaluate a configured alert rule book against numeric descriptors."""

    alerts: tuple[AlertDefinition, ...]
    name: str = "generic-descriptor-alerts"
    source: str = "<memory>"

    @classmethod
    def from_file(cls, path: str | Path | None = None) -> "StructuralAlertEngine":
        """Load an alert rule book from JSON (or YAML, when PyYAML is present)."""
        config_path = Path(path) if path is not None else DEFAULT_ALERT_CONFIG
        data = load_config(config_path)
        definitions = tuple(
            AlertDefinition.from_mapping(item) for item in data.get("alerts", ())
        )
        if not definitions:
            raise ValueError(f"alert rule book {config_path} defines no alerts")
        ids = [d.id for d in definitions]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate alert ids in rule book")
        return cls(
            alerts=definitions,
            name=str(data.get("name", "unnamed-rule-book")),
            source=str(config_path),
        )

    def evaluate(self, descriptors: MolecularDescriptors) -> tuple[AlertHit, ...]:
        """Return every alert that fires for ``descriptors``."""
        hits = (alert.evaluate(descriptors) for alert in self.alerts)
        return tuple(hit for hit in hits if hit is not None)

    def burden(self, hits: Sequence[AlertHit]) -> float:
        """Aggregate severity weight of the supplied hits."""
        return float(sum(hit.weight for hit in hits))

    def endpoint_burden(self, hits: Sequence[AlertHit], endpoint: str) -> float:
        """Aggregate severity weight restricted to one endpoint."""
        return float(
            sum(hit.weight for hit in hits if endpoint in hit.endpoints)
        )
