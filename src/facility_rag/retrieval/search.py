"""Keyword, semantic and hybrid search with revision and access control."""

import re
from dataclasses import dataclass
from typing import Literal

import numpy as np

from facility_rag.models import RetrievedChunk
from facility_rag.retrieval.embeddings import Embedder, Vectors
from facility_rag.store import Store

Mode = Literal["keyword", "semantic", "hybrid"]

# Standard constant for reciprocal rank fusion (Cormack et al., 2009).
RRF_K = 60

STOP_WORDS = """
a an and any are as at be been before by can do does for from has have how i if in is it its
may must of on or our should that the their then there these this to was we what when where
which who why will with you
"""


@dataclass(frozen=True)
class SearchResult:
    chunks: list[RetrievedChunk]
    # Cosine similarity of the closest passage the caller may read, whichever mode was used.
    best_similarity: float


@dataclass(frozen=True)
class _Index:
    version: str | None
    ids: list[int]
    vectors: Vectors
    access: list[str]
    effective: list[bool]


class Retriever:
    def __init__(self, store: Store, embedder: Embedder, candidate_k: int = 20) -> None:
        self._store = store
        self._embedder = embedder
        self._candidate_k = candidate_k
        self._index: _Index | None = None

    def search(
        self,
        query: str,
        groups: frozenset[str],
        top_k: int,
        mode: Mode = "hybrid",
        include_superseded: bool = False,
    ) -> SearchResult:
        """Rank passages. Revision and access filters apply before ranking, never after."""
        index = self._current_index()
        allowed = np.array(
            [
                access in groups and (effective or include_superseded)
                for access, effective in zip(index.access, index.effective, strict=True)
            ],
            dtype=bool,
        )
        if not allowed.any():
            return SearchResult([], 0.0)

        similarity = index.vectors @ self._embedder.embed([query])[0]
        similarity[~allowed] = -np.inf
        order = np.argsort(-similarity)[: min(self._candidate_k, int(allowed.sum()))]
        semantic = [index.ids[i] for i in order]
        keyword = self._keyword(query, {index.ids[i] for i in np.flatnonzero(allowed)})

        rankings = {"semantic": [semantic], "keyword": [keyword], "hybrid": [semantic, keyword]}
        scores: dict[int, float] = {}
        for ranking in rankings[mode]:
            for rank, chunk_id in enumerate(ranking, start=1):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (RRF_K + rank)
        best = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        return SearchResult(self._load(best), float(similarity[order[0]]))

    def mentions(self, term: str, groups: frozenset[str]) -> bool:
        """Say whether an effective document that the caller may read contains the exact term."""
        marks = ", ".join("?" * len(groups))
        with self._store.connect() as db:
            row = db.execute(
                "SELECT 1 FROM chunks c JOIN documents d ON d.id = c.document "  # noqa: S608
                "WHERE d.status = 'effective' AND instr(upper(c.text), ?) > 0 "
                f"AND d.access IN ({marks}) LIMIT 1",
                (term.upper(), *groups),
            ).fetchone()
        return row is not None

    def _keyword(self, query: str, allowed: set[int]) -> list[int]:
        # Quoting each term keeps "AHU-01" together and stops FTS5 operators being interpreted.
        ignored = STOP_WORDS.split()
        terms = [
            f'"{term}"'
            for term in re.findall(r"\w+(?:-\w+)*", query.lower())
            if term not in ignored
        ]
        if not terms:
            return []
        with self._store.connect() as db:
            rows = db.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts)",
                (" OR ".join(terms),),
            )
            return [row["rowid"] for row in rows if row["rowid"] in allowed][: self._candidate_k]

    def _current_index(self) -> _Index:
        """Load the vectors, and load them again after an ingest."""
        with self._store.connect() as db:
            version = self._store.get_meta(db, "index_version")
            if self._index is not None and self._index.version == version:
                return self._index
            built_with = self._store.get_meta(db, "embedder")
            if built_with not in (None, self._embedder.name):
                raise RuntimeError(
                    f"The index was built with {built_with}, not {self._embedder.name}. "
                    "Run `facility-rag ingest` again."
                )
            rows = db.execute(
                "SELECT c.id, c.embedding, d.access, d.status FROM chunks c "
                "JOIN documents d ON d.id = c.document ORDER BY c.id"
            ).fetchall()
        vectors = [np.frombuffer(row["embedding"], dtype=np.float32) for row in rows]
        self._index = _Index(
            version=version,
            ids=[row["id"] for row in rows],
            vectors=np.stack(vectors) if vectors else np.empty((0, 0), dtype=np.float32),
            access=[row["access"] for row in rows],
            effective=[row["status"] == "effective" for row in rows],
        )
        return self._index

    def _load(self, scored: list[tuple[int, float]]) -> list[RetrievedChunk]:
        with self._store.connect() as db:
            chunks = []
            for chunk_id, score in scored:
                row = db.execute(
                    "SELECT c.id AS chunk_id, c.section, c.page, c.text, d.doc_id, d.title, "
                    "d.revision, d.status FROM chunks c JOIN documents d ON d.id = c.document "
                    "WHERE c.id = ?",
                    (chunk_id,),
                ).fetchone()
                if row is not None:
                    chunks.append(RetrievedChunk(**dict(row), score=score))
        return chunks
