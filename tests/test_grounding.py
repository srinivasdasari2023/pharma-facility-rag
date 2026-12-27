import pytest

from facility_rag.answering.grounding import figures, problems
from facility_rag.answering.passages import statements
from facility_rag.models import RetrievedChunk


def source(text: str, section: str = "1. Limits") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=1,
        doc_id="SOP-1",
        title="Pump operation",
        revision=1,
        status="effective",
        score=1.0,
        section=section,
        text=text,
    )


SOURCES = [
    source("The limit is 5 bar. Flush for two minutes."),
    source("Total count is 1,000 ppm. AHU-01 serves FR-101."),
]


@pytest.mark.parametrize(
    "answer",
    [
        "The limit is 5 bar [1].",
        "The limit is 5.0 bar. [1]",
        "Flush for 2 minutes [1]. The count is 1000 ppm [2].",
        "At 7 bar you are above the 5 bar limit [1].",
        "This one is served by AHU-01 [2].",
    ],
)
def test_supported_answers_pass(answer: str) -> None:
    assert problems(answer, "Is 7 bar allowed?", SOURCES) == []


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("The limit is 6 bar [1].", "Figures not in the cited source (6)"),
        ("The limit is 5 bar [2].", "Figures not in the cited source (5)"),
        ("The limit is 5 bar.", "No citation"),
        ("The limit is 5 bar [1]. Stop the pump at once.", "No citation"),
        ("The limit is 5 bar [3].", "does not exist"),
        ("The limit is 5 bar [0].", "does not exist"),
        ("  ", "Empty answer"),
    ],
)
def test_unsupported_answers_are_rejected(answer: str, reason: str) -> None:
    found = problems(answer, "What is the limit?", SOURCES)
    assert len(found) == 1
    assert reason in found[0]


def test_figures_have_one_form() -> None:
    assert figures("1,000 ppm, 5.0 bar and two pumps [3]") == {"1000", "5", "2"}


def test_table_rows_become_labelled_statements() -> None:
    table = "Limits:\n\n| Item | Room A | Room B |\n|---|---|---|\n| Humidity | 35 % | 55 % |"
    assert statements(table) == ["Limits:", "Humidity: Room A 35 %; Room B 55 %."]
