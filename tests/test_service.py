import json

import pytest

from conftest import GENERAL, QUALITY, FakeLLM, make_service
from facility_rag.answering.conversation import resolve
from facility_rag.answering.generators import GenerationError
from facility_rag.store import Store

HUMIDITY = "What is the relative humidity limit in FR-101?"


def test_quotes_the_effective_revision(plant: Store) -> None:
    answer = make_service(plant).ask(HUMIDITY, GENERAL)
    assert answer.outcome == "answered"
    assert answer.method == "extractive"
    assert "35 to 50 %" in answer.text
    assert "35 to 60 %" not in answer.text
    assert answer.citations[0].doc_id == "SOP-HVAC-001"
    assert answer.citations[0].revision == 4


def test_uses_a_supported_llm_draft(plant: Store) -> None:
    llm = FakeLLM("The limit is 35 to 50 % [1].")
    answer = make_service(plant, llm).ask(HUMIDITY, GENERAL)
    assert answer.method == "llm"
    assert answer.text == "The limit is 35 to 50 % [1]."
    assert [c.number for c in answer.citations] == [1]
    assert answer.notes == []


def test_replaces_a_draft_with_a_wrong_figure(plant: Store) -> None:
    answer = make_service(plant, FakeLLM("The limit is 35 to 65 % [1].")).ask(HUMIDITY, GENERAL)
    assert answer.method == "extractive"
    assert "65" not in answer.text
    assert any("65" in note for note in answer.notes)


def test_quotes_when_the_llm_is_down(plant: Store) -> None:
    answer = make_service(plant, FakeLLM(GenerationError("ConnectError"))).ask(HUMIDITY, GENERAL)
    assert answer.method == "extractive"
    assert "ConnectError" in answer.notes[0]


def test_accepts_the_llm_refusal(plant: Store) -> None:
    answer = make_service(plant, FakeLLM("NOT_FOUND")).ask(HUMIDITY, GENERAL)
    assert answer.outcome == "not_found"
    assert answer.citations == []


@pytest.mark.parametrize(
    "question",
    ["Who won the football world cup?", "What is the relative humidity limit in FR-909?"],
)
def test_refuses_without_calling_the_llm(plant: Store, question: str) -> None:
    llm = FakeLLM("Anything [1].")
    answer = make_service(plant, llm).ask(question, GENERAL)
    assert answer.outcome == "not_found"
    assert llm.calls == []


def test_restricted_text_never_reaches_the_llm(plant: Store) -> None:
    question = "Which observations did the internal audit report make on facilities and utilities?"
    llm = FakeLLM("NOT_FOUND")
    make_service(plant, llm).ask(question, GENERAL)
    assert all(not s.doc_id.startswith("RPT-AUD") for _, sources in llm.calls for s in sources)

    make_service(plant, llm).ask(question, QUALITY)
    assert any(s.doc_id.startswith("RPT-AUD") for s in llm.calls[-1][1])


def test_an_unknown_tag_note_does_not_reveal_a_restricted_document(plant: Store) -> None:
    # DPT-101A appears only in the audit report.
    hidden = make_service(plant).ask("What happened to transmitter DPT-101A?", GENERAL)
    absent = make_service(plant).ask("What happened to transmitter DPT-999A?", GENERAL)
    assert hidden.outcome == absent.outcome == "not_found"
    assert hidden.notes[0].replace("101A", "") == absent.notes[0].replace("999A", "")


def test_follow_up_uses_the_session_of_the_same_user_only(plant: Store) -> None:
    service = make_service(plant)
    service.ask("Which rooms does AHU-01 serve?", GENERAL, "session-1")
    same = service.ask("What about AHU-03?", GENERAL, "session-1")
    other = service.ask("What about AHU-03?", QUALITY, "session-1")
    assert same.resolved_question == "Which rooms does AHU-03 serve?"
    assert other.resolved_question == "What about AHU-03?"


@pytest.mark.parametrize(
    ("question", "previous", "expected"),
    [
        ("How often is it tested?", None, "How often is it tested?"),
        ("How often is it tested?", "What is WFI?", "What is WFI? How often is it tested?"),
        ("What is the WFI limit?", "What is AHU-01?", "What is the WFI limit?"),
        ("Why does AHU-02 trip?", "What is AHU-01?", "Why does AHU-02 trip?"),
        ("And AHU-02?", "Limits for ahu-01?", "Limits for AHU-02?"),
    ],
)
def test_resolve(question: str, previous: str | None, expected: str) -> None:
    assert resolve(question, previous) == expected


def test_every_answer_is_logged(plant: Store) -> None:
    service = make_service(plant)
    service.ask(HUMIDITY, GENERAL)
    service.ask("Who won the football world cup?", QUALITY)
    with plant.connect() as db:
        first, second = db.execute("SELECT * FROM audit ORDER BY id").fetchall()
    assert (first["user"], first["outcome"]) == ("asha", "answered")
    assert json.loads(first["sources"])[0]["revision"] == 4
    assert (second["user"], second["outcome"]) == ("ravi", "not_found")
