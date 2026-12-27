"""HTTP API and the web page."""

import hashlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from facility_rag import __version__
from facility_rag.config import Principal, Settings, get_settings
from facility_rag.models import Answer, RetrievedChunk
from facility_rag.records import AssetContext, asset_context
from facility_rag.service import QuestionService, build_service

STATIC = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    session: str | None = Field(default=None, pattern=r"^[A-Za-z0-9-]{8,64}$")


class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)


class Health(BaseModel):
    status: str
    version: str
    documents: int


def create_app(settings: Settings | None = None, service: QuestionService | None = None) -> FastAPI:
    config = settings or get_settings()
    if not config.api_keys and not config.dev_mode:
        raise RuntimeError(
            "Set FACILITY_RAG_API_KEYS, or FACILITY_RAG_DEV_MODE=true for local use only"
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = service or build_service(config)
        yield

    app = FastAPI(title="Facility knowledge assistant", version=__version__, lifespan=lifespan)

    def get_service(request: Request) -> QuestionService:
        found: QuestionService = request.app.state.service
        return found

    def authenticate(x_api_key: Annotated[str | None, Header()] = None) -> Principal:
        if x_api_key:
            # Looking up a hash does not leak the key through response times.
            principal = config.api_keys.get(hashlib.sha256(x_api_key.encode()).hexdigest())
            if principal is not None:
                return principal
        elif config.dev_mode:
            return Principal(user="local-dev", groups=frozenset({"general"}))
        raise HTTPException(status_code=401, detail="A valid X-API-Key header is required")

    Caller = Annotated[Principal, Depends(authenticate)]
    Service = Annotated[QuestionService, Depends(get_service)]

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health(service: Service) -> Health:
        with service.store.connect() as db:
            count = db.execute("SELECT count(*) FROM documents").fetchone()[0]
        return Health(status="ok" if count else "empty index", version=__version__, documents=count)

    @app.post("/ask")
    def ask(body: AskRequest, caller: Caller, service: Service) -> Answer:
        return service.ask(body.question.strip(), caller, body.session)

    @app.post("/search")
    def search(body: SearchRequest, caller: Caller, service: Service) -> list[RetrievedChunk]:
        return service.retriever.search(body.query, caller.groups, body.top_k).chunks

    @app.get("/assets/{tag}")
    def asset(tag: str, caller: Caller, service: Service) -> AssetContext:
        context = asset_context(service.store, tag.upper())
        if context is None:
            raise HTTPException(status_code=404, detail="Unknown asset tag")
        return context

    return app
