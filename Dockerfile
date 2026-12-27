FROM python:3.13-slim-trixie AS build
RUN pip install --no-cache-dir uv==0.11.32
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy FACILITY_RAG_MODEL_DIR=/app/model
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable
RUN .venv/bin/facility-rag fetch-model

FROM python:3.13-slim-trixie
WORKDIR /app
RUN useradd --create-home --uid 10001 app && mkdir /var/lib/facility-rag \
    && chown app /var/lib/facility-rag
COPY --from=build /app/.venv ./.venv
COPY --from=build /app/model ./model
COPY data ./data
ENV PATH=/app/.venv/bin:$PATH \
    FACILITY_RAG_MODEL_DIR=/app/model \
    FACILITY_RAG_DATABASE=/var/lib/facility-rag/facility_rag.db
USER app
VOLUME /var/lib/facility-rag
EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=30s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"]
CMD ["sh", "-c", "facility-rag ingest && exec facility-rag serve --host 0.0.0.0"]
