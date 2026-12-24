# Skill index

The existing [AGENTS.md](AGENTS.md) defines the operating contract. These
playbooks are documentation for a human or compatible assistant; their
presence does not mean an autonomous runtime is running.

- [Author Structural Alert Rule Book](skills/author-structural-alert-rule-book.md)
- [Evidence Handoff Review](skills/evidence-handoff-review.md)
- [Explain Liability Prediction](skills/explain-liability-prediction.md)
- [Triage Compound Series](skills/triage-compound-series.md)
- [Validate And Recalibrate Model](skills/validate-and-recalibrate-model.md)

The evidence-handoff example is a deterministic, offline metadata check.
Bundled examples are synthetic and not validated for clinical or regulatory use.

<!-- review-case -->
## Drug discovery example

[Can I trace this prediction?](skills/review-model-version/SKILL.md) · [Metadata exercise](examples/evidence_case.json) · [Expected JSON](examples/expected-handoff.json)

Request the release identifier from the report author before comparing the reports.

<!-- report-review -->
## Report review

[What do the metric tests cover?](SHOWCASE.md) · [Skill](skills/check-report/SKILL.md) · [Offline reviewer](agents/report.py)

This describes the test inventory, not model accuracy or code coverage.
