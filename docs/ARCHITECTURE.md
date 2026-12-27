# Architecture

## Answering a question

```mermaid
flowchart TD
    Q[Question and API key] --> A[Authenticate: user and document groups]
    A --> F[Resolve follow-up from the user's own session]
    F --> R{Dependency or work-order<br/>question about one asset?}
    R -- yes --> S[Fixed SQL on the equipment register]
    R -- no --> T{Unknown equipment tag?}
    T -- yes --> N[Refuse and give the reason]
    T -- no --> H[Hybrid search: effective revisions<br/>in the caller's groups only]
    H --> C{Closest passage similar enough?}
    C -- no --> N
    C -- yes --> L{Language model configured?}
    L -- no --> X[Quote the best section in full]
    L -- yes --> G[Draft an answer with citations]
    G --> K{Every sentence cited and every<br/>figure in the cited section?}
    K -- yes --> O[Answer with citations]
    K -- no --> X
    G -- model found nothing --> N
    G -- model unavailable --> X
    S --> O
    X --> O
    O --> U[Audit log]
    N --> U
```

## Building the index

```mermaid
flowchart LR
    M[Markdown with metadata] --> V[Validate metadata]
    P[PDF with metadata file] --> V
    V --> C[Split by section, keep page numbers]
    C --> E[Embed locally: MiniLM on ONNX]
    E --> D[(SQLite: text, vectors,<br/>FTS5 keyword index)]
    R[Asset, link and work-order CSV] --> D
```

`facility-rag ingest` compares file hashes, so it only processes what changed. It runs in one
transaction. A bad file, or a second effective revision of the same document, stops the run and
leaves the previous index in place.

## Modules

| Module | Responsibility |
|---|---|
| `ingestion/loader.py` | Reads Markdown and PDF, validates metadata, splits into sections |
| `ingestion/pipeline.py` | Finds new, changed and deleted documents and applies them together |
| `retrieval/embeddings.py` | Runs the embedding model locally; checks the download's SHA-256 |
| `retrieval/search.py` | Keyword, semantic and hybrid ranking, with access and revision filters |
| `answering/generators.py` | Writes an answer: a language model, or a direct quote |
| `answering/grounding.py` | Rejects drafts with missing citations or unsupported figures |
| `answering/conversation.py` | Makes a follow-up question stand on its own |
| `records.py` | Equipment register: dependencies and work orders |
| `service.py` | The flow in the first diagram |
| `store.py` | SQLite schema, sessions and audit log |
| `api.py`, `static/` | HTTP API, API keys and the web page |
| `evaluation.py` | Measures the running system against labelled questions |

## Rules the design protects

1. **A withdrawn revision is never an answer.** The filter applies before ranking. A unique index
   in the database allows one effective revision per document.
2. **Restricted text stays restricted.** Passages outside the caller's groups are removed before
   ranking, so they cannot reach the language model, the answer or the refusal reason.
3. **A figure comes from the cited section.** If a draft contains a number that is not there, the
   user gets a quote instead.
4. **The language model only writes text.** It has no tools and cannot write SQL.

The equipment register has no access groups: any valid API key can read it.

## Decisions

- [1. SQLite and exact vector search](adr/0001-sqlite-and-exact-search.md)
- [2. Hybrid search with rank fusion](adr/0002-hybrid-search.md)
- [3. Deterministic checks on generated answers](adr/0003-deterministic-answer-checks.md)
- [4. No RAG framework](adr/0004-no-framework.md)

## Scaling limits

Search compares the question with every vector in memory. That is simple and exact, and suits a
site's procedures. Speed at large scale has not been measured. SQLite allows one writer at a time,
and each answer writes an audit row, so this design is for one server.
`Store` and `Retriever` are the two classes to replace when moving to a shared database.
