# 4. No RAG framework

**Status:** accepted, December 2026

## Context

The earlier demos were built on LangChain chains. This application needs filters before ranking,
checks after generation and a clear audit trail.

## Decision

Write the flow directly in Python, with small interfaces for the embedder and the generator.

## Consequences

- `service.py` shows the whole flow, and tests replace the model with a few lines.
- Fewer dependencies to patch.
- New model providers need an adapter. Any server with an OpenAI-compatible endpoint works through
  the existing one.
