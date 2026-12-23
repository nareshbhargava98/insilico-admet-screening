---
name: triage-compound-series
description: Screen a batch of numeric molecular descriptors for hERG, hepatotoxicity and oral-bioavailability liabilities, then rank the series for progression.
---

# Skill: Triage a compound series

Use this workflow when a medicinal chemist supplies descriptor tables for a
series and wants a prioritised progression list.

## Inputs

A JSON file shaped as `{"compounds": [ ... ]}` where each record carries
`name`, `molecular_weight`, `clogp`, `tpsa`, `hbd`, `hba`,
`rotatable_bonds`, `aromatic_rings`, and optionally `basic_pka` and
`structural_flags`.

## Steps

1. Validate the input file: confirm every record parses with
   `MolecularDescriptors.from_mapping` and reject out-of-range values rather
   than silently clipping them.
2. Run `admet-screen --compounds <file> --format json --out triage.json`.
3. Read the `validation` block first. If any endpoint ROC-AUC on the held-out
   split falls below 0.75, say so before quoting any per-compound number.
4. Rank compounds by `composite_liability` ascending; break ties using the
   number of high-severity alerts, then by Lipinski/Veber rule status.
5. For the three worst compounds, quote the top two feature contributions per
   endpoint so the chemist can see which descriptor drives the score.
6. Propose a descriptor-level design direction for each liability (for
   example: reduce cLogP, raise TPSA, cap rotatable bonds).

## Output contract

A short table of `name | hERG | hepatotox | low-F | alerts | verdict`, then a
bulleted rationale per deprioritised compound, then the mandatory statement
that all scores come from models fitted to synthetic data and are not
experimental evidence.

## Stop conditions

- Stop and ask for clarification if descriptor units are ambiguous.
- Refuse to translate the output into a clinical, dosing or safety claim.
