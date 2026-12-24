# Drug discovery: What do the metric tests cover?

Count test functions with the test_roc_ prefix in the metrics module.

**Source:** tests/test_metrics.py in `insilico-admet-screening`. The download includes the aggregate snapshot,
not the underlying dataset. These are synthetic project examples or software checks.

| Measure | Value |
| --- | ---: |
| Metric test functions | 10 |
| ROC test functions | 6 |

**Calculation:** 6 ÷ 10 × 100 = 60%

The ROC tests cover ties, constant scores and inverted rankings. Separate checks address calibration error and invalid inputs. **Limit:** This describes the test inventory, not model accuracy or code coverage.

## Reproduce the calculation

From the extracted folder or repository root, use Python 3.11 or later. No dependencies or API keys are needed.

```console
python -m agents.report
python -m agents.report prompt
```

The first command calculates the [result](examples/report-result.json) from the
[source snapshot](examples/report-input.json). It does not rerun the underlying study.
The second prints the [model prompt](examples/report-prompt.txt) locally.

## Check a Claude or ChatGPT answer

Optionally paste only the supplied prompt into a new chat. Save the JSON reply without
Markdown fences as `reply.json`. Use `Get-Content -Raw reply.json | python -m agents.report check`
in PowerShell or `python -m agents.report check < reply.json` in a POSIX shell.
Try removing a source in a copy: the checker should reject it. No data is sent automatically.
Agreement checks arithmetic and provenance, not scientific validity.

[Review skill](skills/check-report/SKILL.md) · Research and education only. Human review required.
