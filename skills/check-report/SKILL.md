---
name: check-report
description: Reconcile the aggregate figures in the drug discovery example and verify a proposed JSON summary.
---

# What do the metric tests cover?

1. Use `examples/report-input.json` only. The figures are a snapshot from tests/test_metrics.py.
2. Count test functions with the test_roc_ prefix in the metrics module. Keep the units and source references together.
3. Run `python -m agents.report` and compare with `examples/report-result.json`.
4. To evaluate a model answer, pass its raw JSON to `python -m agents.report check` on standard input.
   Reject mismatched values, missing sources and changed review status.
5. Explain this limit: This describes the test inventory, not model accuracy or code coverage. Leave approval to a human.
