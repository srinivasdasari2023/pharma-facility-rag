# Pharma Facility Knowledge Assistant

[![CI](https://github.com/srinivasdasari2023/pharma-facility-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/srinivasdasari2023/pharma-facility-rag/actions/workflows/ci.yml)

Question answering over the procedures, manuals and equipment records of a pharmaceutical plant.
Every answer names the document, revision and section it came from. When the documents do not hold
the answer, it says so.

![Web page with a cited answer about the water loop and a list of rooms affected by an air handling unit](docs/images/web-page.png)

## The problem

An engineer with an alarm at 2 a.m. needs one limit from hundreds of pages of procedures. A plain
chatbot over those pages is risky in three ways:

| Risk | What this project does |
|---|---|
| It quotes a withdrawn revision | Only effective revisions are searched, and the database allows one per document |
| It invents or misreads a limit | A draft with a figure that is not in the cited section is replaced with a direct quote |
| It shows a restricted report | Documents outside the user's groups are removed before search, not after |

It also answers "What is affected if AHU-02 stops?" from the equipment register, using fixed SQL
rather than a language model, and writes every question and answer to an audit log.

> The plant, its documents and its limits are fictional and were written for this project. This is
> a portfolio project, not a validated GMP system. Do not use its content to run real equipment.

## Results

Measured on 58 test questions. [Method, failures and limits](docs/EVALUATION.md).

| Measure | Result |
|---|---|
| Right section ranked first: keyword, semantic, **hybrid** | 0.786, 0.810, **0.881** |
| Right section in the top 3, hybrid | 0.976 |
| Correct answers, quotes only | 35 of 44, with 4 wrong or incomplete and 5 refused |
| Correct answers, with a small local model (Qwen3 1.7B) | 35 of 44, with none wrong and 9 refused |
| Withdrawn revision in the top 3, without and with the filter | 9 of 42, 0 of 42 |

The most serious known error: without a language model, one question about water for injection was
answered with the purified water limit.

## Run it

You need [uv](https://docs.astral.sh/uv/). No account or API key is needed.

```bash
git clone https://github.com/srinivasdasari2023/pharma-facility-rag.git
cd pharma-facility-rag
uv sync
cp .env.example .env                # development mode, general documents only
uv run facility-rag fetch-model     # embedding model, 83 MB
uv run facility-rag ingest
uv run facility-rag serve           # http://127.0.0.1:8000
```

Or with Docker:

```bash
docker build -t facility-rag .
docker run -p 127.0.0.1:8000:8000 -e FACILITY_RAG_DEV_MODE=true facility-rag
```

Ask from the command line, as a member of the quality group:

```bash
uv run facility-rag ask "Which pressure transmitters were used after their calibration due date?" --group general --group quality
```

### Add a language model

Answers are quoted from the documents by default. To have them written in plain sentences, set
`FACILITY_RAG_LLM_BASE_URL` and `FACILITY_RAG_LLM_MODEL` to any server with an OpenAI-compatible
endpoint. The published results used a local llama.cpp server; other providers have not been
tested. See [`.env.example`](.env.example).

### API

| Request | Purpose |
|---|---|
| `POST /ask` | Answer with citations. Send the same `session` to ask follow-up questions |
| `POST /search` | Matching sections only |
| `GET /assets/{tag}` | An asset, what depends on it, and its work orders |
| `GET /health` | Status and number of indexed documents |

Send the key in the `X-API-Key` header. Interactive documentation is at `/docs`.

### Add documents

Put Markdown files with a metadata block in `data/documents`, as in the
[examples](data/documents), or put a PDF there with a `<name>.pdf.yaml` file beside it that holds
the same fields. Then run `facility-rag ingest` again; only changed files are processed.

## How it works

Hybrid search (BM25 and local embeddings) finds the sections, an optional language model drafts an
answer, and plain code checks the draft against its sources before anyone sees it. Text, vectors,
keyword index and audit log share one SQLite file.

The [architecture document](docs/ARCHITECTURE.md) has the diagrams, the module list and the
decision records.

**Stack:** Python, FastAPI, SQLite FTS5, ONNX Runtime, NumPy, Docker, GitHub Actions.

## Development

```bash
uv run pytest                   # needs no model or network
uv run ruff check && uv run mypy
uv run facility-rag evaluate --check eval/minimums.json
```

## Background

This application replaces several separate learning demos on PDF question answering, chat history,
hybrid search, SQL and graph queries. It was written from the start for this purpose; no demo code
was carried over. It was built with AI assistance (Claude).

[Status](PROJECT_STATUS.md) · [Roadmap](ROADMAP.md) · [Changelog](CHANGELOG.md) · [Security](SECURITY.md) · [MIT licence](LICENSE)
