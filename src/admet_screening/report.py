"""Human-readable rendering of screening results."""

from __future__ import annotations

from typing import Sequence

from admet_screening.pipeline import ADMETScreener, ScreeningResult

__all__ = ["render_report", "render_result", "render_validation_table"]

_WIDTH = 78
DISCLAIMER = (
    "DISCLAIMER: research and educational use only. Models are fitted to "
    "bundled SYNTHETIC data and are not validated for clinical, regulatory "
    "or any other decision-making use."
)


def _rule(char: str = "-") -> str:
    return char * _WIDTH


def render_validation_table(screener: ADMETScreener) -> str:
    """Render the held-out validation metrics for every endpoint."""
    lines = [
        _rule("="),
        "MODEL VALIDATION (held-out split of the synthetic training set)",
        _rule("="),
        f"training records: {screener.n_training_samples}   seed: {screener.seed}",
        "",
        f"{'endpoint':<18}{'n':>5}{'AUC':>8}{'acc':>8}{'prec':>8}{'rec':>8}{'Brier':>9}",
        _rule(),
    ]
    for endpoint, model in screener.endpoint_models.items():
        m = model.validation_metrics
        lines.append(
            f"{endpoint:<18}{m.n_samples:>5}{m.roc_auc:>8.3f}{m.accuracy:>8.3f}"
            f"{m.precision:>8.3f}{m.recall:>8.3f}{m.brier_score:>9.4f}"
        )
    return "\n".join(lines)


def render_result(result: ScreeningResult, top_features: int = 3) -> str:
    """Render one compound's screening outcome."""
    compound = result.compound
    lines = [
        _rule("="),
        f"COMPOUND: {compound.name}",
        _rule("="),
        f"  MW {compound.molecular_weight:.1f} | cLogP {compound.clogp:.2f} | "
        f"TPSA {compound.tpsa:.1f} | HBD {compound.hbd:.0f} | HBA {compound.hba:.0f}",
        f"  RotB {compound.rotatable_bonds:.0f} | ArRings {compound.aromatic_rings:.0f} "
        f"| basic pKa {compound.basic_pka:.2f}",
        "",
        "  Calibrated liability probabilities",
        _rule(),
    ]

    for endpoint, prediction in result.predictions.items():
        lines.append(
            f"    {endpoint:<18} {prediction.probability:6.3f}  "
            f"[{prediction.band:^10}]  alert burden {prediction.alert_burden:.2f}"
        )
        for contribution in prediction.explanation.top(top_features):
            lines.append(
                f"        {contribution.feature:<18} "
                f"{contribution.contribution:+.3f} log-odds "
                f"({contribution.direction})"
            )

    lines.extend(["", "  Rule filters", _rule()])
    for rule in result.rules:
        status = "PASS" if rule.passed else "FAIL"
        detail = (
            "; ".join(v.describe() for v in rule.violations)
            if rule.violations
            else "no criteria breached"
        )
        lines.append(f"    {rule.rule_set:<24} {status:<5} {detail}")

    lines.extend(["", "  Structural / physicochemical alerts", _rule()])
    if result.alerts:
        for hit in result.alerts:
            lines.append(f"    [{hit.severity:^6}] {hit.title}")
            for reason in hit.reasons:
                lines.append(f"             - {reason}")
    else:
        lines.append("    none fired")

    lines.extend(
        [
            "",
            f"  Composite liability: {result.composite_liability:.3f}",
            f"  Triage verdict     : {result.triage.upper()}",
        ]
    )
    return "\n".join(lines)


def render_report(
    screener: ADMETScreener,
    results: Sequence[ScreeningResult],
    top_features: int = 3,
) -> str:
    """Render the full CLI report: validation panel, per-compound detail, summary."""
    sections = [
        _rule("="),
        "IN-SILICO ADMET AND SAFETY LIABILITY SCREENING REPORT",
        _rule("="),
        DISCLAIMER,
        "",
        render_validation_table(screener),
        "",
    ]
    sections.extend(render_result(result, top_features) + "\n" for result in results)

    sections.extend(
        [
            _rule("="),
            "TRIAGE SUMMARY",
            _rule("="),
            f"{'compound':<24}{'hERG':>8}{'hepatotox':>12}{'low F':>8}"
            f"{'alerts':>8}  verdict",
            _rule(),
        ]
    )
    for result in results:
        sections.append(
            f"{result.compound.name:<24}"
            f"{result.predictions['herg'].probability:>8.3f}"
            f"{result.predictions['hepatotoxicity'].probability:>12.3f}"
            f"{result.predictions['bioavailability'].probability:>8.3f}"
            f"{len(result.alerts):>8}  {result.triage}"
        )
    sections.extend(["", DISCLAIMER])
    return "\n".join(sections)
