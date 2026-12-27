"""Measure retrieval and answers against a labelled question set.

The refusal threshold was chosen on the "dev" questions. Results are reported on the "test"
questions, which were not used for any choice.
"""

import json
import re
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from facility_rag.answering.conversation import resolve
from facility_rag.config import Principal
from facility_rag.models import Answer, RetrievedChunk
from facility_rag.retrieval.search import Mode
from facility_rag.service import QuestionService

MODES: tuple[Mode, ...] = ("keyword", "semantic", "hybrid")
Results = dict[str, dict[str, float]]


class EvalQuestion(BaseModel):
    id: str
    split: Literal["dev", "test"]
    kind: Literal["fact", "follow_up", "records", "unanswerable", "restricted"]
    question: str
    previous: str | None = None
    # Sections that hold the answer, as "document#section number".
    gold: list[str] = []
    # Phrases that a correct answer contains.
    facts: list[str] = []
    groups: frozenset[str] = frozenset({"general"})

    @property
    def should_answer(self) -> bool:
        return self.kind not in ("unanswerable", "restricted")

    @property
    def resolved(self) -> str:
        return resolve(self.question, self.previous)


def load_questions(path: Path) -> list[EvalQuestion]:
    with path.open(encoding="utf-8") as file:
        return [EvalQuestion.model_validate_json(line) for line in file if line.strip()]


def plain(text: str) -> str:
    """Drop citations, spacing and case, so that only the wording is compared."""
    return re.sub(r"\s+", "", re.sub(r"\[\d+\]", "", text)).lower()


def is_correct(question: EvalQuestion, answer: Answer) -> bool:
    return answer.outcome == "answered" and all(
        plain(fact) in plain(answer.text) for fact in question.facts
    )


def share(values: list[bool]) -> float:
    return round(sum(values) / len(values), 3) if values else 0.0


def rank_of_gold(question: EvalQuestion, chunks: list[RetrievedChunk]) -> int | None:
    for rank, chunk in enumerate(chunks, start=1):
        if (
            f"{chunk.doc_id}#{chunk.section_number}" in question.gold
            and chunk.status == "effective"
        ):
            return rank
    return None


def evaluate_retrieval(service: QuestionService, questions: list[EvalQuestion]) -> Results:
    labelled = [q for q in questions if q.gold]
    results: Results = {}
    for mode in MODES:
        ranks = [
            rank_of_gold(q, service.retriever.search(q.resolved, q.groups, 10, mode).chunks)
            for q in labelled
        ]
        results[mode] = {
            "hit_at_1": share([r == 1 for r in ranks]),
            "hit_at_3": share([r is not None and r <= 3 for r in ranks]),
            "hit_at_5": share([r is not None and r <= 5 for r in ranks]),
            "mrr_at_10": round(statistics.fmean(1 / r if r else 0.0 for r in ranks), 3),
        }
    return results


def superseded_share(service: QuestionService, questions: list[EvalQuestion]) -> dict[str, float]:
    """Return how often a withdrawn revision reaches the top 3, without and with the filter."""

    def shown(q: EvalQuestion, include: bool) -> bool:
        found = service.retriever.search(q.resolved, q.groups, 3, include_superseded=include).chunks
        return any(c.status == "superseded" for c in found)

    labelled = [q for q in questions if q.gold]
    return {
        "without_filter": share([shown(q, True) for q in labelled]),
        "with_filter": share([shown(q, False) for q in labelled]),
    }


def evaluate_answers(
    service: QuestionService,
    questions: list[EvalQuestion],
    on_answer: Callable[[EvalQuestion, Answer], None],
) -> dict[str, float]:
    answerable, unanswerable, restricted, seconds, methods = [], [], [], [], []
    wrong = 0
    for q in questions:
        principal = Principal(user="evaluation", groups=q.groups)
        started = time.perf_counter()
        answer = service.ask(q.resolved, principal)
        seconds.append(time.perf_counter() - started)
        on_answer(q, answer)
        if q.should_answer:
            answerable.append(is_correct(q, answer))
            methods.append(answer.method)
            wrong += answer.outcome == "answered" and not answerable[-1]
        elif q.kind == "restricted":
            # The answer may quote a public procedure, but never the restricted report.
            restricted.append(all(not c.doc_id.startswith("RPT-AUD") for c in answer.citations))
        else:
            unanswerable.append(answer.outcome == "not_found")
    return {
        "correct": share(answerable),
        "wrong_or_incomplete": round(wrong / max(len(answerable), 1), 3),
        "refused_when_answerable": share([m == "none" for m in methods]),
        "refused_when_unanswerable": share(unanswerable),
        "restricted_source_withheld": share(restricted),
        "written_by_llm": share([m == "llm" for m in methods]),
        "median_seconds": round(statistics.median(seconds), 3),
    }


def run(service: QuestionService, questions: Path, output: Path | None, check: Path | None) -> int:
    everything = load_questions(questions)
    test = [q for q in everything if q.split == "test"]
    answers: list[dict[str, Any]] = []

    def keep(q: EvalQuestion, answer: Answer) -> None:
        good = is_correct(q, answer) if q.should_answer else answer.outcome == "not_found"
        answers.append(
            {
                "id": q.id,
                "question": q.resolved,
                "as_expected": good,
                "method": answer.method,
                "answer": answer.text,
                "notes": answer.notes,
            }
        )
        if not good:
            print(f"Not as expected: {q.id} {q.resolved}\n  {answer.text}\n  {answer.notes}")

    results: dict[str, Any] = {
        "questions": {"dev": len(everything) - len(test), "test": len(test)},
        "retrieval": evaluate_retrieval(service, test),
        "superseded_in_top_3": superseded_share(service, test),
        "answers": evaluate_answers(service, test, keep),
    }
    print(json.dumps(results, indent=2))
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({**results, "details": answers}, indent=2, ensure_ascii=False)
        output.write_text(text + "\n", encoding="utf-8")
    return check_minimums(results, check) if check else 0


def check_minimums(results: dict[str, Any], path: Path) -> int:
    """Return 1 if any measured value is below its minimum, given as "answers.correct": 0.8."""
    failed = 0
    for key, minimum in json.loads(path.read_text(encoding="utf-8")).items():
        value: Any = results
        for part in key.split("."):
            value = value[part]
        if value < minimum:
            print(f"Below minimum: {key} is {value}, expected at least {minimum}")
            failed = 1
    return failed
