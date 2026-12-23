"""Loading of the bundled synthetic dataset from disk."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from admet_screening.descriptors import FEATURE_NAMES
from admet_screening.synthetic_data import DEFAULT_DATASET_PATH, SyntheticDataset

__all__ = ["DEFAULT_DATASET_PATH", "load_dataset"]


def load_dataset(path: str | Path | None = None) -> SyntheticDataset:
    """Load the synthetic dataset JSON into a :class:`SyntheticDataset`.

    If the file is absent it is generated on demand using the default seed,
    so a fresh checkout always works.
    """
    target = Path(path) if path is not None else DEFAULT_DATASET_PATH
    if not target.is_file():
        from admet_screening.synthetic_data import write_dataset

        write_dataset(target)

    payload = json.loads(target.read_text(encoding="utf-8"))
    feature_names = tuple(payload["feature_names"])
    if feature_names != FEATURE_NAMES:
        raise ValueError(
            "dataset feature order does not match the descriptor contract"
        )

    records = payload["records"]
    x = np.array(
        [[float(record[feature]) for feature in feature_names] for record in records],
        dtype=np.float64,
    )
    endpoints = list(payload["endpoints"])
    labels = {
        endpoint: np.array(
            [int(record["labels"][endpoint]) for record in records], dtype=np.int64
        )
        for endpoint in endpoints
    }
    return SyntheticDataset(
        feature_names=feature_names,
        x=x,
        labels=labels,
        compound_ids=tuple(str(record["name"]) for record in records),
        seed=int(payload.get("seed", 0)),
    )
