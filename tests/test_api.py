import hashlib
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from conftest import QUALITY, make_service
from facility_rag.api import create_app
from facility_rag.config import Settings
from facility_rag.store import Store

KEY = "test-key"
HEADERS = {"X-API-Key": KEY}


def settings(**values: object) -> Settings:
    return Settings(_env_file=None, **values)  # type: ignore[arg-type, call-arg]


@pytest.fixture
def client(plant: Store) -> Iterator[TestClient]:
    keys = {hashlib.sha256(KEY.encode()).hexdigest(): QUALITY}
    with TestClient(create_app(settings(api_keys=keys), make_service(plant))) as test_client:
        yield test_client


def test_refuses_to_start_without_access_control(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FACILITY_RAG_DEV_MODE", raising=False)
    with pytest.raises(RuntimeError, match="FACILITY_RAG_API_KEYS"):
        create_app(settings())


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_a_valid_key_is_required(client: TestClient, headers: dict[str, str]) -> None:
    body = {"question": "What is the humidity limit?", "query": "humidity"}
    assert client.post("/ask", json=body, headers=headers).status_code == 401
    assert client.post("/search", json=body, headers=headers).status_code == 401
    assert client.get("/assets/AHU-01", headers=headers).status_code == 401


def test_dev_mode_reads_general_documents_only(plant: Store) -> None:
    app = create_app(settings(dev_mode=True), make_service(plant))
    with TestClient(app) as local:
        found = local.post("/search", json={"query": "internal audit report", "top_k": 20}).json()
        rejected = local.post("/search", json={"query": "audit"}, headers={"X-API-Key": "wrong"})
    assert found
    assert all(not c["doc_id"].startswith("RPT-AUD") for c in found)
    assert rejected.status_code == 401


def test_ask(client: TestClient) -> None:
    question = {"question": "What is the relative humidity limit in FR-101?"}
    body = client.post("/ask", json=question, headers=HEADERS).json()
    assert body["outcome"] == "answered"
    assert "35 to 50 %" in body["text"]
    assert body["citations"][0]["doc_id"] == "SOP-HVAC-001"


@pytest.mark.parametrize(
    "body",
    [{"question": "a"}, {"question": "x" * 501}, {"question": "A question?", "session": "../x"}],
)
def test_invalid_input(client: TestClient, body: dict[str, str]) -> None:
    assert client.post("/ask", json=body, headers=HEADERS).status_code == 422


def test_assets(client: TestClient) -> None:
    body = client.get("/assets/ahu-02", headers=HEADERS).json()
    assert [a["tag"] for a in body["downstream"]] == ["PR-201", "PR-202"]
    assert client.get("/assets/XX-99", headers=HEADERS).status_code == 404


def test_health_and_page_need_no_key(client: TestClient) -> None:
    assert client.get("/health").json()["documents"] == 14
    assert "Facility knowledge assistant" in client.get("/").text


def test_health_reports_an_empty_index(store: Store) -> None:
    with TestClient(create_app(settings(dev_mode=True), make_service(store))) as local:
        assert local.get("/health").json()["status"] == "empty index"
