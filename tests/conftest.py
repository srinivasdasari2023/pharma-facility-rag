from pathlib import Path

import pytest

from facility_rag.config import Principal
from facility_rag.ingestion.pipeline import ingest
from facility_rag.models import RetrievedChunk
from facility_rag.records import load_records
from facility_rag.retrieval.embeddings import HashingEmbedder
from facility_rag.service import QuestionService
from facility_rag.store import Store

DATA = Path(__file__).parents[1] / "data"
GENERAL = Principal(user="asha", groups=frozenset({"general"}))
QUALITY = Principal(user="ravi", groups=frozenset({"general", "quality"}))


class FakeLLM:
    """Returns a fixed reply, or raises a fixed error, and keeps what it was sent."""

    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.calls: list[tuple[str, list[RetrievedChunk]]] = []

    def generate(self, question: str, sources: list[RetrievedChunk]) -> str:
        self.calls.append((question, sources))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def write_document(
    folder: Path,
    name: str,
    *,
    doc_id: str = "SOP-1",
    revision: int = 1,
    status: str = "effective",
    access: str = "general",
    body: str = "## 1. Limits\n\nThe limit is 5 bar.\n",
) -> Path:
    path = folder / name
    path.write_text(
        f"---\ndoc_id: {doc_id}\ntitle: Test procedure\nrevision: {revision}\n"
        f"status: {status}\neffective_date: 2026-01-01\ndepartment: Utilities\n"
        f"access: {access}\n---\n\n# Test procedure\n\n{body}",
        encoding="utf-8",
    )
    return path


def make_service(store: Store, llm: FakeLLM | None = None) -> QuestionService:
    return QuestionService(
        store, HashingEmbedder(), llm, top_k=4, candidate_k=20, min_similarity=0.2
    )


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "test.db")


@pytest.fixture
def plant(store: Store) -> Store:
    """The sample plant, indexed with the test embedder."""
    ingest(store, HashingEmbedder(), DATA / "documents")
    load_records(store, DATA / "records")
    return store
