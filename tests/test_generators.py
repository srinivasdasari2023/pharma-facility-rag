import json

import httpx
import pytest

from facility_rag.answering.generators import (
    NOT_FOUND,
    ChatGenerator,
    ExtractiveGenerator,
    GenerationError,
)
from test_grounding import SOURCES


def generator(handler: httpx.MockTransport) -> ChatGenerator:
    chat = ChatGenerator("http://llm.test/v1", "small-model", "secret", 5, "/no_think")
    chat._client = httpx.Client(
        base_url=chat._client.base_url, headers=chat._client.headers, transport=handler
    )
    return chat


def reply(content: object, finish_reason: str = "stop") -> httpx.MockTransport:
    body = {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}
    return httpx.MockTransport(lambda _: httpx.Response(200, json=body))


def test_request_and_reply() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        message = {"content": "<think>5 bar?</think>\n\nThe limit is 5 bar [1]."}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    text = generator(httpx.MockTransport(handler)).generate("What is the limit?", SOURCES)
    assert text == "The limit is 5 bar [1]."
    assert str(sent[0].url) == "http://llm.test/v1/chat/completions"
    assert sent[0].headers["Authorization"] == "Bearer secret"
    body = json.loads(sent[0].content)
    assert body["model"] == "small-model"
    assert body["messages"][0]["content"].endswith("/no_think")
    assert "[2] Pump operation" in body["messages"][1]["content"]


@pytest.mark.parametrize(
    "transport",
    [
        httpx.MockTransport(lambda _: httpx.Response(500)),
        httpx.MockTransport(lambda _: httpx.Response(200, text="not json")),
        httpx.MockTransport(lambda _: httpx.Response(200, json={"choices": []})),
        reply(None),
        reply("The limit is", finish_reason="length"),
    ],
)
def test_unusable_replies(transport: httpx.MockTransport) -> None:
    with pytest.raises(GenerationError):
        generator(transport).generate("What is the limit?", SOURCES)


def test_extractive_quotes_the_whole_best_section() -> None:
    text = ExtractiveGenerator().generate("What is the limit?", SOURCES)
    assert text == "The limit is 5 bar.\nFlush for two minutes. [1]"
    assert ExtractiveGenerator().generate("What is the limit?", []) == NOT_FOUND
