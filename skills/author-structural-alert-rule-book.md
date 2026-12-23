---
name: author-structural-alert-rule-book
description: Extend or replace the structural-alert rule book with original, generically described alerts without touching the implementation.
---

# Skill: Author a structural-alert rule book

The alert engine reads a JSON (or YAML) document, so new alerts are data.

## Schema

```json
{
  "name": "my-rule-book",
  "alerts": [
    {
      "id": "stable_identifier",
      "title": "Short human title",
      "description": "Original explanation of the liability rationale.",
      "severity": "low | medium | high",
      "endpoints": ["herg", "hepatotoxicity", "bioavailability"],
      "descriptor_conditions": [
        { "feature": "clogp", "operator": "ge", "value": 4.0 }
      ],
      "any_flags": ["user_declared_flag"]
    }
  ]
}
```

`descriptor_conditions` are conjunctive (all must hold). `any_flags` is
disjunctive (at least one declared flag must match). Supported operators are
`gt`, `ge`, `lt`, `le`, `eq`. Supported features are the eight descriptors in
the input schema.

## Steps

1. Write each alert description in your own words. Never paste text from a
   publication, vendor documentation, or a commercial alert collection.
2. Keep every alert explainable: one or two conditions, each justifiable by a
   generally accepted physicochemical argument.
3. Assign severity conservatively; `high` should be rare.
4. Validate by loading the file with `StructuralAlertEngine.from_file(path)`
   and asserting the expected alerts fire on deliberately constructed
   positive and negative probe compounds.
5. Run the screen with `admet-screen --alerts <path>` and compare the triage
   summary against the previous rule book.

## Stop conditions

- Stop if asked to reproduce a proprietary or patented alert set; decline and
  offer to write generic equivalents instead.
- Stop if an alert cannot be expressed from the eight available descriptors or
  user-declared flags; propose a descriptor extension instead of hidden logic.
