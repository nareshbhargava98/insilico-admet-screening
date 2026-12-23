---
name: explain-liability-prediction
description: Produce a transparent, per-feature explanation of why one compound received a given ADMET liability score.
---

# Skill: Explain a single liability prediction

Use this workflow when someone challenges a score and asks "why".

## Steps

1. Screen the single compound and retrieve its `PredictionExplanation` for the
   endpoint under discussion.
2. State the calibrated probability and its qualitative band.
3. Report the additive decomposition: the model is linear in standardised
   descriptors, so `logit(p) = intercept + sum_i w_i * z_i` holds exactly.
   Confirm the contributions sum back to the logit before presenting them.
4. List every contribution with its sign and magnitude in log-odds, ordered by
   absolute size. Translate each into chemistry language, for example
   "cLogP sits 1.8 standard deviations above the training mean, adding +1.7
   log-odds of modelled hERG liability".
5. Separately report any fired alerts and rule violations. Do **not** blend
   them into the probability; they are independent evidence.
6. Name the limits: the training data are synthetic, the feature set is only
   eight descriptors, and the model cannot see structure, stereochemistry,
   salt form or assay conditions.

## Output contract

Probability, band, ranked contribution list, alert/rule findings, limitations
paragraph, disclaimer.

## Stop conditions

- Never present the explanation as a mechanistic cause; it is an attribution
  of a statistical model, not a biological finding.
- Refuse requests to restate the score as a safety guarantee.
