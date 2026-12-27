"""Bring the index in line with the document folder."""

import hashlib
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from facility_rag.ingestion.loader import DocumentError, load, metadata_file
from facility_rag.retrieval.embeddings import Embedder
from facility_rag.store import Store


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.removed)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes())
    sidecar = metadata_file(path)
    if sidecar.exists():
        digest.update(sidecar.read_bytes())
    return digest.hexdigest()


def ingest(store: Store, embedder: Embedder, folder: Path) -> IngestReport:
    """Add, update and remove documents in one transaction.

    An invalid document stops the run and leaves the previous index in place, so a bad file can
    never leave the index half updated.
    """
    if not folder.is_dir():
        raise DocumentError(f"{folder} is not a folder")
    files = {
        path.relative_to(folder).as_posix(): path
        for path in sorted(folder.rglob("*"))
        if path.suffix in {".md", ".pdf"}
    }
    report = IngestReport()
    with store.connect() as db:
        if store.get_meta(db, "embedder") != embedder.name:
            # Vectors from different models cannot be compared, so start again.
            db.execute("DELETE FROM chunks_fts")
            db.execute("DELETE FROM documents")
            store.set_meta(db, "embedder", embedder.name)
        indexed = {
            row["source"]: row["content_hash"]
            for row in db.execute("SELECT source, content_hash FROM documents")
        }
        for source in sorted(indexed.keys() - files.keys()):
            store.delete_document(db, source)
            report.removed.append(source)

        pending = []
        for source, path in files.items():
            content_hash = file_hash(path)
            if indexed.get(source) == content_hash:
                report.unchanged.append(source)
                continue
            if source in indexed:
                store.delete_document(db, source)
                report.updated.append(source)
            else:
                report.added.append(source)
            pending.append((source, path, content_hash))

        for source, path, content_hash in pending:
            meta, chunks = load(path)
            # Title and section give a short passage the context it needs to be found.
            bodies = [f"{meta.title}. {c.section}. {c.text}" for c in chunks]
            try:
                store.insert_document(
                    db, source, content_hash, meta, chunks, bodies, embedder.embed(bodies)
                )
            except sqlite3.IntegrityError as error:
                raise DocumentError(
                    f"{source}: {meta.doc_id} already has revision {meta.revision} "
                    "or another effective revision"
                ) from error
        if report.changed:
            version = int(store.get_meta(db, "index_version") or 0) + 1
            store.set_meta(db, "index_version", str(version))
    return report
