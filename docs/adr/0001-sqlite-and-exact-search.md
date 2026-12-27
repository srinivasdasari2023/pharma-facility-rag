# 1. SQLite and exact vector search

**Status:** accepted, December 2026

## Context

The index needs vectors, keyword search, metadata filters, sessions and an audit log. One site has
hundreds of procedures, not millions. The earlier demos used FAISS files, Chroma and Pinecone.

## Decision

Keep everything in one SQLite file. FTS5 provides BM25 keyword search. Vectors are stored as bytes
and compared exactly with NumPy.

## Consequences

- An ingest is one transaction, so text, vectors and keyword index cannot disagree.
- Access and revision filters are exact. Approximate indexes can lose results when they filter.
- There is no service to run and no document text leaves the server.
- One server only, and memory grows with the number of passages. PostgreSQL with pgvector is the
  planned step after that.
