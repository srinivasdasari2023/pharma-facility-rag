"""SQLite storage for documents, chunks, sessions and the audit log.

One file holds everything, so a backup or a rollback covers the index and the audit log together.
"""

import datetime as dt
import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from facility_rag.models import Answer, Chunk, DocumentMeta

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL UNIQUE,
    content_hash TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    title TEXT NOT NULL,
    revision INTEGER NOT NULL,
    status TEXT NOT NULL,
    effective_date TEXT NOT NULL,
    department TEXT NOT NULL,
    access TEXT NOT NULL,
    UNIQUE (doc_id, revision)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_effective_revision
    ON documents (doc_id) WHERE status = 'effective';
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document INTEGER NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    section TEXT NOT NULL,
    page INTEGER,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5 (body, tokenize = 'porter unicode61');
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY,
    session TEXT NOT NULL,
    user TEXT NOT NULL,
    question TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS turns_by_session ON turns (session, user);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY,
    asked_at TEXT NOT NULL,
    user TEXT NOT NULL,
    question TEXT NOT NULL,
    resolved_question TEXT NOT NULL,
    outcome TEXT NOT NULL,
    method TEXT NOT NULL,
    answer TEXT NOT NULL,
    sources TEXT NOT NULL,
    notes TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS assets (
    tag TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    asset_class TEXT NOT NULL,
    location TEXT NOT NULL,
    criticality TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS asset_links (
    source TEXT NOT NULL REFERENCES assets (tag),
    target TEXT NOT NULL REFERENCES assets (tag),
    relation TEXT NOT NULL,
    PRIMARY KEY (source, target, relation)
);
CREATE TABLE IF NOT EXISTS work_orders (
    work_order TEXT PRIMARY KEY,
    tag TEXT NOT NULL REFERENCES assets (tag),
    opened_on TEXT NOT NULL,
    closed_on TEXT NOT NULL,
    status TEXT NOT NULL,
    summary TEXT NOT NULL
);
"""


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Open a connection whose work commits together or not at all."""
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    # Index

    @staticmethod
    def get_meta(db: sqlite3.Connection, key: str) -> str | None:
        row = db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row["value"])

    @staticmethod
    def set_meta(db: sqlite3.Connection, key: str, value: str) -> None:
        db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))

    @staticmethod
    def delete_document(db: sqlite3.Connection, source: str) -> None:
        db.execute(
            "DELETE FROM chunks_fts WHERE rowid IN (SELECT c.id FROM chunks c "
            "JOIN documents d ON d.id = c.document WHERE d.source = ?)",
            (source,),
        )
        db.execute("DELETE FROM documents WHERE source = ?", (source,))

    @staticmethod
    def insert_document(
        db: sqlite3.Connection,
        source: str,
        content_hash: str,
        meta: DocumentMeta,
        chunks: Sequence[Chunk],
        bodies: Sequence[str],
        embeddings: NDArray[np.float32],
    ) -> None:
        document = db.execute(
            "INSERT INTO documents (source, content_hash, doc_id, title, revision, status, "
            "effective_date, department, access) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                source,
                content_hash,
                meta.doc_id,
                meta.title,
                meta.revision,
                meta.status,
                meta.effective_date.isoformat(),
                meta.department,
                meta.access,
            ),
        ).lastrowid
        for chunk, body, embedding in zip(chunks, bodies, embeddings, strict=True):
            chunk_id = db.execute(
                "INSERT INTO chunks (document, section, page, text, embedding) "
                "VALUES (?, ?, ?, ?, ?)",
                (document, chunk.section, chunk.page, chunk.text, embedding.tobytes()),
            ).lastrowid
            db.execute("INSERT INTO chunks_fts (rowid, body) VALUES (?, ?)", (chunk_id, body))

    # Conversation

    def previous_question(self, session: str, user: str) -> str | None:
        """Return the last question of a session, only to the user who asked it."""
        with self.connect() as db:
            row = db.execute(
                "SELECT question FROM turns WHERE session = ? AND user = ? "
                "ORDER BY id DESC LIMIT 1",
                (session, user),
            ).fetchone()
        return None if row is None else str(row["question"])

    def add_turn(self, session: str, user: str, question: str) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT INTO turns (session, user, question) VALUES (?, ?, ?)",
                (session, user, question),
            )

    # Audit

    def record_answer(self, user: str, question: str, answer: Answer) -> None:
        sources = [
            {"doc_id": c.doc_id, "revision": c.revision, "section": c.section}
            for c in answer.citations
        ]
        with self.connect() as db:
            db.execute(
                "INSERT INTO audit (asked_at, user, question, resolved_question, outcome, "
                "method, answer, sources, notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                    user,
                    question,
                    answer.resolved_question,
                    answer.outcome,
                    answer.method,
                    answer.text,
                    json.dumps(sources),
                    json.dumps(answer.notes),
                ),
            )
