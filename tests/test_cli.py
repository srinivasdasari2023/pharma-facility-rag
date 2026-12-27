from pathlib import Path

import pytest

from conftest import DATA, write_document
from facility_rag import cli
from facility_rag.config import Settings
from facility_rag.retrieval.embeddings import HashingEmbedder


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    config = Settings(
        database=tmp_path / "cli.db",
        documents_dir=DATA / "documents",
        records_dir=DATA / "records",
    )
    monkeypatch.setattr(cli, "get_settings", lambda: config)
    monkeypatch.setattr(cli, "MiniLMEmbedder", lambda _: HashingEmbedder())
    monkeypatch.setattr("facility_rag.service.MiniLMEmbedder", lambda _: HashingEmbedder())
    return config


def test_ingest_then_ask(settings: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["ingest"]) == 0
    assert "14 added" in capsys.readouterr().out
    assert cli.main(["ask", "What is affected if CH-01 stops?"]) == 0
    assert "8 asset(s) are downstream of CH-01" in capsys.readouterr().out


def test_ingest_reports_a_bad_document(
    settings: Settings, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "docs"
    folder.mkdir()
    write_document(folder, "bad.md", status="draft")
    settings.documents_dir = folder
    assert cli.main(["ingest"]) == 1
    assert "Nothing was changed" in capsys.readouterr().err
