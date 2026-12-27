# 2. Hybrid search with rank fusion

**Status:** accepted, December 2026

## Context

Staff ask in plain words ("the room is too warm") and by exact code ("F0022", "AHU-01"). Semantic
search is weak on codes, and keyword search is weak on paraphrase.

## Decision

Run both and merge them with reciprocal rank fusion, using the usual constant of 60. It needs no
tuning and no comparison between BM25 scores and cosine similarity.

## Consequences

- On the test questions hybrid search puts the right section first more often than either method
  alone. See [EVALUATION.md](../EVALUATION.md).
- The refusal threshold still uses cosine similarity, because fused scores only show order.
