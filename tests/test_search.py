from pathlib import Path

import pytest

from conftest import GENERAL, QUALITY, write_document
from facility_rag.ingestion.pipeline import ingest
from facility_rag.retrieval.embeddings import HashingEmbedder
from facility_rag.retrieval.search import Mode, Retriever
from facility_rag.store import Store


@pytest.mark.parametrize("mode", ["keyword", "semantic", "hybrid"])
def test_every_mode_applies_access_and_revision_rules(plant: Store, mode: Mode) -> None:
    retriever = Retriever(plant, HashingEmbedder())
    query = "audit differential pressure transmitters AHU-01 air changes per hour humidity"
    found = retriever.search(query, GENERAL.groups, 100, mode).chunks
    assert found
    assert all(c.status == "effective" for c in found)
    assert all(not c.doc_id.startswith("RPT-AUD") for c in found)

    everything = retriever.search(query, QUALITY.groups, 100, mode, include_superseded=True).chunks
    assert any(c.status == "superseded" for c in everything)
    assert any(c.doc_id.startswith("RPT-AUD") for c in everything)


def test_no_groups_means_no_results(plant: Store) -> None:
    result = Retriever(plant, HashingEmbedder()).search("humidity limit", frozenset(), 5)
    assert result.chunks == []
    assert result.best_similarity == 0.0


def test_empty_index(store: Store) -> None:
    result = Retriever(store, HashingEmbedder()).search("humidity", GENERAL.groups, 5)
    assert result.chunks == []


def test_keyword_search_treats_input_as_plain_words(plant: Store) -> None:
    retriever = Retriever(plant, HashingEmbedder())
    for query in ('F0022" OR "1', "NEAR(a b)", "title: *", "the of and", "';--"):
        retriever.search(query, GENERAL.groups, 5, "keyword")
    top = retriever.search("F0022", GENERAL.groups, 1, "keyword").chunks[0]
    assert (top.doc_id, top.section_number) == ("MAN-AHU-100", "2")


def test_new_documents_are_found_without_a_restart(store: Store, tmp_path: Path) -> None:
    folder = tmp_path / "docs"
    folder.mkdir()
    write_document(folder, "a.md")
    ingest(store, HashingEmbedder(), folder)
    retriever = Retriever(store, HashingEmbedder())
    assert len(retriever.search("limit bar", GENERAL.groups, 5).chunks) == 1
    write_document(folder, "b.md", doc_id="SOP-2")
    ingest(store, HashingEmbedder(), folder)
    assert len(retriever.search("limit bar", GENERAL.groups, 5).chunks) == 2


def test_index_from_another_model_is_refused(plant: Store) -> None:
    class OtherEmbedder(HashingEmbedder):
        name = "other"

    with pytest.raises(RuntimeError, match="built with hashing-512"):
        Retriever(plant, OtherEmbedder()).search("humidity", GENERAL.groups, 5)
