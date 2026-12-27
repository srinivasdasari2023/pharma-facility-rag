# 3. Deterministic checks on generated answers

**Status:** accepted, December 2026

## Context

In a plant, a wrong limit is worse than no answer. A second language model could judge each answer,
but it costs another call and can be wrong in the same way as the first.

## Decision

Check every draft with plain code: each sentence has a citation, each citation exists, and each
figure appears in the cited section or in the question. If a check fails, quote the best section.

## Consequences

- The checks are fast, repeatable and testable, and the reason for a rejection is logged.
- They do not check meaning. A sentence can cite the right section, use the right figure and still
  be wrong. The web page therefore shows the source under every answer.
- Correct answers without a citation are rejected too, which small models trigger at times.
