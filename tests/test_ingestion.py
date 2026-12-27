from pathlib import Path

import pytest
from fpdf import FPDF

from conftest import write_document
from facility_rag.ingestion.loader import MAX_CHARS, DocumentError, load, split_long
from facility_rag.ingestion.pipeline import ingest
from facility_rag.retrieval.embeddings import HashingEmbedder
from facility_rag.store import Store


def sources(store: Store) -> list[str]:
    with store.connect() as db:
        return [r["source"] for r in db.execute("SELECT source FROM documents ORDER BY source")]


def test_markdown_is_split_by_section(tmp_path: Path) -> None:
    body = "## 1. Scope\n\nPumps.\n\n## 2. Limits\n\nBelow 5 bar.\n"
    meta, chunks = load(write_document(tmp_path, "a.md", body=body))
    assert meta.doc_id == "SOP-1"
    assert [(c.section, c.text) for c in chunks] == [
        ("1. Scope", "Pumps."),
        ("2. Limits", "Below 5 bar."),
    ]


def test_pdf_keeps_page_and_section_across_a_page_break(tmp_path: Path) -> None:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in ("1. Scope\nThis covers pump P-11.", "It also covers P-12.\n2. Limits\nMax 5 bar."):
        pdf.add_page()
        pdf.multi_cell(0, 8, text)
    path = tmp_path / "a.pdf"
    pdf.output(str(path))
    (tmp_path / "a.pdf.yaml").write_text(
        "doc_id: MAN-1\ntitle: Pump manual\nrevision: 1\nstatus: effective\n"
        "effective_date: 2026-01-01\ndepartment: Utilities\naccess: general\n"
    )
    _, chunks = load(path)
    assert [(c.section, c.page) for c in chunks] == [
        ("1. Scope", 1),
        ("1. Scope", 2),
        ("2. Limits", 2),
    ]
    assert "P-12" in chunks[1].text


def test_long_text_is_split_without_losing_words() -> None:
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    parts = split_long(text)
    assert len(parts) > 1
    assert all(len(part) <= MAX_CHARS for part in parts)
    assert " ".join(parts).split() == text.split()


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("No metadata here", "metadata block is missing"),
        ("---\ndoc_id: SOP-1\n---\n## 1. A\n\nText", "invalid metadata"),
    ],
)
def test_bad_metadata_is_rejected(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "bad.md"
    path.write_text(content)
    with pytest.raises(DocumentError, match=message):
        load(path)


def test_pdf_without_metadata_file_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.4")
    with pytest.raises(DocumentError, match=r"a\.pdf\.yaml is missing"):
        load(tmp_path / "a.pdf")


def test_ingest_only_touches_what_changed(store: Store, tmp_path: Path) -> None:
    folder = tmp_path / "docs"
    folder.mkdir()
    write_document(folder, "a.md", doc_id="SOP-1")
    write_document(folder, "b.md", doc_id="SOP-2")
    first = ingest(store, HashingEmbedder(), folder)
    assert first.added == ["a.md", "b.md"]

    write_document(folder, "a.md", doc_id="SOP-1", body="## 1. Limits\n\nNow 6 bar.\n")
    (folder / "b.md").unlink()
    write_document(folder, "c.md", doc_id="SOP-3")
    second = ingest(store, HashingEmbedder(), folder)
    assert (second.added, second.updated, second.removed) == (["c.md"], ["a.md"], ["b.md"])

    third = ingest(store, HashingEmbedder(), folder)
    assert not third.changed
    assert sources(store) == ["a.md", "c.md"]


def test_two_effective_revisions_are_refused_and_nothing_changes(
    store: Store, tmp_path: Path
) -> None:
    folder = tmp_path / "docs"
    folder.mkdir()
    write_document(folder, "r1.md", revision=1)
    ingest(store, HashingEmbedder(), folder)
    write_document(folder, "r2.md", revision=2)
    with pytest.raises(DocumentError, match="another effective revision"):
        ingest(store, HashingEmbedder(), folder)
    assert sources(store) == ["r1.md"]

    write_document(folder, "r1.md", revision=1, status="superseded")
    ingest(store, HashingEmbedder(), folder)
    assert sources(store) == ["r1.md", "r2.md"]


def test_missing_folder_does_not_empty_the_index(plant: Store, tmp_path: Path) -> None:
    before = sources(plant)
    with pytest.raises(DocumentError, match="is not a folder"):
        ingest(plant, HashingEmbedder(), tmp_path / "missing")
    assert sources(plant) == before


def test_changing_the_embedding_model_rebuilds_the_index(plant: Store, tmp_path: Path) -> None:
    class OtherEmbedder(HashingEmbedder):
        name = "other"

    folder = tmp_path / "docs"
    folder.mkdir()
    write_document(folder, "a.md")
    assert ingest(plant, OtherEmbedder(), folder).added == ["a.md"]
    assert sources(plant) == ["a.md"]
