# Evaluation

Measured on 27 December 2026 with version 0.1.0. The full results, with every answer, are in
[`eval/results`](../eval/results).

## Method

- **Documents:** 13 effective procedures and reports and one withdrawn revision, all written for
  this project.
- **Questions:** 78 in [`eval/questions.jsonl`](../eval/questions.jsonl), of which 20 are for
  development and 58 for testing. The test set has 44 answerable questions, 12 that the documents do not answer,
  and 2 that only a restricted report answers.
- **Labels:** 42 answerable questions name the section that holds the answer; the other 2 use the
  equipment register. An answer is correct when it contains the expected facts, such as "35 to 50 %".
- **Refusal threshold:** 0.40, chosen on the development questions only.

## Retrieval

Share of 42 test questions where the right section is ranked first, or in the top 3 or 5.

| Search | First | Top 3 | Top 5 | MRR@10 |
|---|---|---|---|---|
| Keyword (BM25) | 0.786 | 0.976 | 1.000 | 0.878 |
| Semantic (MiniLM) | 0.810 | 0.952 | 0.976 | 0.883 |
| **Hybrid** | **0.881** | 0.976 | 1.000 | **0.931** |

Hybrid puts the right section first for 37 questions, against 34 for semantic and 33 for keyword.
With a set this small, a gap of three questions is a sign, not proof.

**Withdrawn revisions:** with the revision filter off, a withdrawn revision appeared in the top 3
for 9 of 42 questions (0.214), although only one document has an old revision. With the filter on,
none did.

## Answers

| Measure | Quotes only | With Qwen3 1.7B |
|---|---|---|
| Correct | 35 of 44 (0.795) | 35 of 44 (0.795) |
| Wrong or incomplete | 4 of 44 (0.091) | 0 of 44 |
| Refused, although the documents hold the answer | 5 of 44 (0.114) | 9 of 44 (0.205) |
| Refused when the documents hold no answer | 11 of 12 (0.917) | 12 of 12 |
| Restricted report withheld | 2 of 2 | 2 of 2 |

Qwen3 1.7B is a small model (4-bit, run on 4 CPU cores with llama.cpp, reasoning off). It did not
raise the number of correct answers. It turned wrong quotes into correct answers or refusals, and
also refused some questions that a quote answered. Median time per question was 3.7 seconds, on a
machine that was also doing other work.

Four of its drafts failed the source check and were replaced with a quote. Three had a sentence
without a citation, and one had a figure that was not in the section it cited.

## Known failures

- **Similar systems get confused.** "What is the alert limit for microbes in WFI?" was answered
  with a quote from the purified water procedure, which has a different limit. This is the most
  serious error found, and the first item for the roadmap after refusals.
- **The threshold refuses informal questions.** "How much grease goes into each fan bearing?" is
  answered in the maintenance manual, but its similarity is below 0.40.
- **Extra advice can pass the checks.** Asked about high vibration, the model correctly said to
  stop the fan, then added "Replace the fan if necessary", which is not in the manual. The answer
  still counts as correct here, because the test looks for expected facts, not for extra claims.

## Limits of this evaluation

- The same author wrote the documents and the questions, so real questions will be harder.
- The quoting method changed once after a first look at the test results. The first version quoted
  two single sentences and was correct on 32 of 44 test questions. Quoting a full section did
  slightly better on the development questions (11 of 12, against 10) and keeps the conditions
  around a limit. Treat the quote results as slightly optimistic for that reason.
- One small model and one embedding model were tested.

## Run it again

```bash
uv run facility-rag evaluate --check eval/minimums.json
```

CI runs this command without a language model and fails when a result falls below its minimum.
