"""Numeric molecular descriptor contract.

The screening stack deliberately consumes *numeric descriptors* rather than
chemical structures. This keeps the project runnable without a cheminformatics
toolkit: descriptors may come from any source (RDKit, a vendor table, a
spreadsheet, or a literature value) as long as the units below are respected.

Descriptor units
----------------
molecular_weight
    Daltons (g/mol).
clogp
    Calculated octanol/water partition coefficient, log10 units.
tpsa
    Topological polar surface area in square angstroms, as defined by
    Ertl, Rohde and Selzer (2000), J. Med. Chem. 43, 3714-3717.
hbd / hba
    Counts of hydrogen-bond donors and acceptors (Lipinski convention).
rotatable_bonds
    Count of rotatable bonds (Veber convention).
aromatic_rings
    Count of aromatic ring systems.
basic_pka
    pKa of the most basic centre; use ``None`` (mapped to 0.0 strength) when
    the molecule has no basic centre.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

FEATURE_NAMES: tuple[str, ...] = (
    "molecular_weight",
    "clogp",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "aromatic_rings",
    "basic_pka",
)

#: Physically plausible bounds used for input validation.
FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "molecular_weight": (1.0, 5000.0),
    "clogp": (-15.0, 15.0),
    "tpsa": (0.0, 1000.0),
    "hbd": (0.0, 50.0),
    "hba": (0.0, 80.0),
    "rotatable_bonds": (0.0, 100.0),
    "aromatic_rings": (0.0, 20.0),
    "basic_pka": (0.0, 14.0),
}

__all__ = [
    "FEATURE_BOUNDS",
    "FEATURE_NAMES",
    "MolecularDescriptors",
    "descriptor_matrix",
]


@dataclass(frozen=True, slots=True)
class MolecularDescriptors:
    """A single compound described by eight interpretable descriptors.

    ``basic_pka`` is stored as ``0.0`` for compounds without a basic centre so
    that the feature remains a dense numeric column.
    """

    name: str
    molecular_weight: float
    clogp: float
    tpsa: float
    hbd: float
    hba: float
    rotatable_bonds: float
    aromatic_rings: float
    basic_pka: float = 0.0
    structural_flags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for feature in FEATURE_NAMES:
            value = float(getattr(self, feature))
            if not np.isfinite(value):
                raise ValueError(f"{self.name}: {feature} must be finite")
            low, high = FEATURE_BOUNDS[feature]
            if not low <= value <= high:
                raise ValueError(
                    f"{self.name}: {feature}={value!r} outside plausible range "
                    f"[{low}, {high}]"
                )
        object.__setattr__(
            self, "structural_flags", tuple(str(f) for f in self.structural_flags)
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "MolecularDescriptors":
        """Build descriptors from a plain mapping, tolerating missing optionals."""
        payload: dict[str, Any] = {"name": str(data.get("name", "unnamed"))}
        for feature in FEATURE_NAMES:
            if feature == "basic_pka":
                raw = data.get(feature)
                payload[feature] = 0.0 if raw is None else float(raw)
                continue
            if feature not in data:
                raise KeyError(f"missing required descriptor {feature!r}")
            payload[feature] = float(data[feature])
        payload["structural_flags"] = tuple(data.get("structural_flags", ()) or ())
        return cls(**payload)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation."""
        payload = asdict(self)
        payload["structural_flags"] = list(self.structural_flags)
        return payload

    def to_vector(self) -> np.ndarray:
        """Return the descriptors as a ``(8,)`` float64 feature vector."""
        return np.array(
            [float(getattr(self, feature)) for feature in FEATURE_NAMES],
            dtype=np.float64,
        )


def descriptor_matrix(
    compounds: Sequence[MolecularDescriptors] | Iterable[MolecularDescriptors],
) -> np.ndarray:
    """Stack descriptor vectors into an ``(n_samples, 8)`` design matrix."""
    rows = [compound.to_vector() for compound in compounds]
    if not rows:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)
    return np.vstack(rows)
