"""Command-line interface for the ADMET screening pipeline.

Examples
--------
Run the bundled demo set::

    admet-screen

Screen your own descriptors and emit JSON::

    admet-screen --compounds my_compounds.json --format json --out result.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from admet_screening.model import TrainingConfig
from admet_screening.pipeline import ADMETScreener, ScreeningResult
from admet_screening.report import DISCLAIMER, render_report
from admet_screening.synthetic_data import DEFAULT_SEED

DEFAULT_COMPOUNDS = Path(__file__).parent / "data" / "example_compounds.json"

__all__ = ["DEFAULT_COMPOUNDS", "build_parser", "load_compound_records", "main"]


def load_compound_records(path: str | Path) -> list[dict[str, Any]]:
    """Read a compound input file.

    Accepted shapes: a top-level list of records, or an object with a
    ``compounds`` (or ``records``) list.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        records = payload.get("compounds") or payload.get("records") or []
    else:
        raise ValueError("input must be a JSON list or object")
    if not records:
        raise ValueError(f"no compound records found in {path}")
    return [dict(record) for record in records]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="admet-screen",
        description=(
            "Descriptor-based in-silico ADMET and safety liability screening. "
            + DISCLAIMER
        ),
    )
    parser.add_argument(
        "--compounds",
        default=str(DEFAULT_COMPOUNDS),
        help="JSON file of descriptor records (defaults to the bundled demo set).",
    )
    parser.add_argument(
        "--format", choices=("text", "json"), default="text", help="Output format."
    )
    parser.add_argument("--out", default=None, help="Write the report to this file.")
    parser.add_argument(
        "--alerts", default=None, help="Alternative structural-alert rule book."
    )
    parser.add_argument(
        "--dataset", default=None, help="Alternative synthetic training set."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Training seed.")
    parser.add_argument(
        "--top-features",
        type=int,
        default=3,
        help="Number of explanatory features shown per endpoint.",
    )
    return parser


def _json_payload(
    screener: ADMETScreener, results: Sequence[ScreeningResult]
) -> dict[str, Any]:
    return {
        "disclaimer": DISCLAIMER,
        "training": {
            "n_samples": screener.n_training_samples,
            "seed": screener.seed,
            "data_provenance": "SYNTHETIC",
        },
        "validation": screener.validation_summary(),
        "results": [result.to_dict() for result in results],
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    screener = ADMETScreener.fit_default(
        dataset_path=args.dataset,
        alert_config=args.alerts,
        config=TrainingConfig(seed=args.seed),
    )
    results = screener.screen_records(load_compound_records(args.compounds))

    if args.format == "json":
        output = json.dumps(_json_payload(screener, results), indent=2)
    else:
        output = render_report(screener, results, top_features=args.top_features)

    if args.out:
        target = Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(output + "\n", encoding="utf-8")
        print(f"report written to {target}")
    else:
        print(output)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
