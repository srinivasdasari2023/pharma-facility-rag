"""The question set must stay valid, or the published results mean nothing."""

import json
from pathlib import Path

from conftest import DATA, make_service
from facility_rag.evaluation import check_minimums, load_questions, plain, run
from facility_rag.ingestion.loader import load
from facility_rag.store import Store

QUESTIONS = Path(__file__).parents[1] / "eval" / "questions.jsonl"


def test_labels_match_the_documents() -> None:
    sections: dict[str, str] = {}
    for path in (DATA / "documents").glob("*.md"):
        meta, chunks = load(path)
        if meta.status == "effective":
            for chunk in chunks:
                sections[f"{meta.doc_id}#{chunk.section.split('.')[0]}"] = plain(chunk.text)
    questions = load_questions(QUESTIONS)
    assert len({q.id for q in questions}) == len(questions)
    for q in questions:
        if q.gold:
            text = "".join(sections[gold] for gold in q.gold)
            assert all(plain(fact) in text for fact in q.facts), q.id
        assert bool(q.facts) == q.should_answer, q.id


def test_run_writes_results(plant: Store, tmp_path: Path) -> None:
    output = tmp_path / "results.json"
    assert run(make_service(plant), QUESTIONS, output, None) == 0
    results = json.loads(output.read_text())
    assert len(results["details"]) == results["questions"]["test"]
    assert results["superseded_in_top_3"]["with_filter"] == 0
    assert results["answers"]["restricted_source_withheld"] == 1


def test_check_fails_below_a_minimum(tmp_path: Path) -> None:
    path = tmp_path / "minimums.json"
    path.write_text('{"answers.correct": 0.8}')
    assert check_minimums({"answers": {"correct": 0.8}}, path) == 0
    assert check_minimums({"answers": {"correct": 0.7}}, path) == 1
