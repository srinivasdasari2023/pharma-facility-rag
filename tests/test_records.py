import pytest

from conftest import DATA
from facility_rag.records import answer_from_records, asset_context, find_tags, load_records
from facility_rag.store import Store


def test_downstream_follows_every_step(plant: Store) -> None:
    context = asset_context(plant, "RO-01")
    assert context is not None
    assert [a.tag for a in context.downstream] == [
        "EDI-01", "FR-101", "LP-01", "PR-201", "PR-202", "ST-01", "TK-05", "TK-10",
    ]  # fmt: skip


def test_a_loop_in_the_links_ends(plant: Store) -> None:
    with plant.connect() as db:
        db.execute("INSERT INTO asset_links VALUES ('FR-101', 'CH-01', 'returns')")
    context = asset_context(plant, "CH-01")
    assert context is not None
    tags = [a.tag for a in context.downstream]
    assert "CH-01" not in tags
    assert len(tags) == len(set(tags))


def test_work_order_questions(plant: Store) -> None:
    every = answer_from_records(plant, "Show the work orders for ahu-01")
    still_open = answer_from_records(plant, "Any open work orders for AHU-01?")
    none = answer_from_records(plant, "Any open work orders for CH-02?")
    assert every is not None and "WO-2601" in every.text and "WO-2617" in every.text
    assert still_open is not None and "WO-2601" not in still_open.text
    assert none is not None and "no matching work orders" in none.text


@pytest.mark.parametrize(
    "question",
    [
        "What is the humidity limit in FR-101?",
        "What is affected if CH-99 stops?",
        "What is affected if a chiller stops?",
        "Is AHU-01 affected by CH-01?",
    ],
)
def test_other_questions_go_to_the_documents(plant: Store, question: str) -> None:
    assert answer_from_records(plant, question) is None


def test_loading_again_replaces_the_register(plant: Store) -> None:
    assert load_records(plant, DATA / "records") == {
        "assets": 17,
        "asset_links": 20,
        "work_orders": 5,
    }


def test_find_tags() -> None:
    assert find_tags("ahu-01 then AHU-02, AHU-01 and SOP-HVAC-001") == ["AHU-01", "AHU-02"]
