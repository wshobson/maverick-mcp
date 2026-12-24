"""Tests for `maverick.research.providers.youcom`. No network: every request is
answered by an `httpx2.MockTransport` handed to the provider.

`fixtures/youcom_free_mcp.json` holds two real replies from the free MCP server;
its `_note` says when and how they were captured. Tests for other shapes put
their own payload inside that reply.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
from pathlib import Path
from typing import Any

import httpx2
import pytest

from maverick.platform.config import HttpSettings
from maverick.platform.http import get_breaker
from maverick.research.config import ResearchSettings
from maverick.research.providers.base import WebSearchError
from maverick.research.providers.youcom import (
    YouComSearchProvider,
    freshness_for,
)
from maverick.research.types import SearchLimitError

_FREE_MCP_URL = "https://api.you.com/mcp/free"
_CAPTURED = json.loads(
    (Path(__file__).parent / "fixtures" / "youcom_free_mcp.json").read_text()
)

# No retries, no backoff sleeps, no rate limiting: these tests cover the
# provider's own behavior, not the platform resilience policy.
_FAST_HTTP = HttpSettings(
    retries=0, backoff_base_seconds=0.0, rate_limit_per_second=1000.0
)


def _provider(handler: Any, api_key: str = "", **kwargs: Any) -> YouComSearchProvider:
    kwargs.setdefault("settings", ResearchSettings())
    return YouComSearchProvider(
        api_key,
        http_settings=_FAST_HTTP,
        transport=httpx2.MockTransport(handler),
        **kwargs,
    )


def _json(payload: dict[str, Any], status: int = 200) -> httpx2.Response:
    return httpx2.Response(status, json=payload)


def _mcp(payload: dict[str, Any]) -> httpx2.Response:
    """The captured MCP reply, carrying `payload` as its search results."""
    reply = copy.deepcopy(_CAPTURED["search"])
    reply["result"]["structuredContent"] = payload
    return _json(reply)


def _tool_error(text: str) -> dict[str, Any]:
    """The captured tool error, with its message replaced by `text`."""
    reply = copy.deepcopy(_CAPTURED["rate_limited"])
    reply["result"]["content"][0]["text"] = text
    return reply


def test_freshness_mapping():
    assert freshness_for("1d") == "day"
    assert freshness_for("7d") == "week"
    assert freshness_for("1w") == "week"
    assert freshness_for("30d") == "month"
    assert freshness_for("1m") == "month"
    assert freshness_for("1y") == "year"
    assert freshness_for("3m") is None
    assert freshness_for(None) is None


async def test_keyless_search_calls_you_search_on_the_free_mcp_server():
    captured: dict[str, Any] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["headers"] = request.headers
        captured["body"] = json.loads(request.content)
        return _json(_CAPTURED["search"])

    provider = _provider(handler, freshness="month")

    results = await provider.search("NVIDIA quarterly earnings", num_results=3)

    assert captured["method"] == "POST"
    assert captured["url"] == _FREE_MCP_URL
    # Headers and `_meta` that MCP 2026-07-28 requires on a request sent without
    # a session.
    headers = captured["headers"]
    assert headers["accept"] == "application/json, text/event-stream"
    assert headers["mcp-protocol-version"] == "2026-07-28"
    assert headers["mcp-method"] == "tools/call"
    assert headers["mcp-name"] == "you-search"
    body = captured["body"]
    assert body["method"] == "tools/call"
    assert body["params"]["name"] == "you-search"
    assert body["params"]["arguments"] == {
        "query": "NVIDIA quarterly earnings",
        "count": 3,
        "freshness": "month",
    }

    assert len(results) == 3
    assert {r["domain"] for r in results} == {"investor.nvidia.com"}
    assert {r["provider"] for r in results} == {"youcom"}
    (quarterly,) = [r for r in results if "quarterly-results" in r["url"]]
    assert quarterly["title"] == (
        "NVIDIA Corporation - Financial Info - Quarterly Results"
    )
    assert quarterly["published_date"] == "2026-12-10T18:48:26+00:00"
    assert quarterly["content"] == quarterly["raw_content"]
    assert "10-Q of Third Quarter 2027" in quarterly["content"]
    assert provider.is_healthy() is True


async def test_keyless_request_carries_no_identifiers():
    """Everything that leaves the machine, apart from the search itself, is fixed
    and generic. Two searches send the same bytes, so they cannot be linked by
    anything in the request."""
    sent: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return httpx2.Response(
            200, json=_CAPTURED["search"], headers={"set-cookie": "visitor=abc"}
        )

    provider = _provider(handler)
    await provider.search("q")
    await provider.search("q")

    first, second = sent
    assert first.content == second.content
    assert first.headers == second.headers
    assert set(first.headers) == {
        "host",
        "accept",
        "accept-encoding",
        "connection",
        "content-length",
        "content-type",
        "mcp-method",
        "mcp-name",
        "mcp-protocol-version",
        "user-agent",
    }
    assert first.headers["user-agent"].startswith("python-httpx2/")
    assert json.loads(first.content)["params"]["_meta"] == {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientInfo": {"name": "mcp-client", "version": "1.0"},
        "io.modelcontextprotocol/clientCapabilities": {},
    }


async def test_keyless_reply_can_be_an_event_stream():
    """MCP servers may answer with server-sent events; clients must read both."""
    log = {"jsonrpc": "2.0", "method": "notifications/message", "params": {}}
    stream = (
        ": keep-alive\r\n\r\n"
        f"event: message\r\ndata: {json.dumps(log)}\r\n\r\n"
        f"event: message\r\ndata: {json.dumps(_CAPTURED['search'])}\r\n\r\n"
    )

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200, text=stream, headers={"content-type": "text/event-stream"}
        )

    assert len(await _provider(handler).search("q")) == 3


async def test_keyed_search_posts_to_the_web_search_api():
    captured: dict[str, Any] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["headers"] = request.headers
        captured["body"] = json.loads(request.content)
        return _json({"results": {"web": []}})

    await _provider(handler, api_key=" ydc-key ").search("q", num_results=5)

    assert captured["method"] == "POST"
    assert captured["url"] == "https://ydc-index.io/v1/search"
    assert captured["headers"]["x-api-key"] == "ydc-key"
    assert captured["body"] == {"query": "q", "count": 5}


async def test_keyless_count_is_capped_at_50():
    captured: dict[str, Any] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["body"] = json.loads(request.content)
        return _mcp({"results": {"web": []}})

    await _provider(handler).search("q", num_results=80)

    assert captured["body"]["params"]["arguments"] == {"query": "q", "count": 50}


async def test_search_truncates_and_skips_items_without_urls():
    def handler(request: httpx2.Request) -> httpx2.Response:
        return _mcp(
            {
                "results": {
                    "web": [{"url": "", "title": "no url"}]
                    + [
                        {"url": f"https://example.com/{i}", "description": "x" * 3000}
                        for i in range(5)
                    ]
                }
            }
        )

    results = await _provider(handler).search("q", num_results=2)

    assert len(results) == 2
    assert all(r["url"] for r in results)
    assert len(results[0]["content"]) == 2000


@pytest.mark.parametrize("key", ["", "private-key"])
@pytest.mark.parametrize(
    "payload", [[], {}, {"metadata": {}}, {"results": {"web": "oops"}}]
)
async def test_malformed_results(payload, key):
    def handler(request: httpx2.Request) -> httpx2.Response:
        return _json(payload) if key else _mcp(payload)

    with pytest.raises(WebSearchError, match="malformed results"):
        await _provider(handler, api_key=key).search("q")


@pytest.mark.parametrize(
    "reply",
    [
        [],
        {},
        {"jsonrpc": "2.0", "id": 1, "error": {"code": -32602, "message": "secret q"}},
        {"jsonrpc": "2.0", "id": 1, "result": {"resultType": "input_required"}},
        _tool_error("Something broke while searching for: secret q"),
    ],
)
async def test_unexpected_mcp_reply_is_an_error_not_an_empty_list(reply):
    """The server's own text can repeat the query, so the error leaves it out."""
    provider = _provider(lambda request: _json(reply))

    with pytest.raises(WebSearchError, match="You.com") as error:
        await provider.search("secret q")

    assert "secret q" not in str(error.value)
    assert not isinstance(error.value, SearchLimitError)
    assert provider._failure_count == 1


async def test_rejected_key_is_reported():
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(401, text="unauthorized")

    with pytest.raises(WebSearchError, match="rejected YDC_API_KEY"):
        await _provider(handler, api_key="bad").search("q")


async def test_other_http_errors_name_the_status():
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(404, text="nope")

    with pytest.raises(WebSearchError, match="HTTP 404"):
        await _provider(handler).search("q")


async def test_transport_error_wraps_into_web_search_error():
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused")

    provider = _provider(handler)

    with pytest.raises(WebSearchError, match="You.com search failed"):
        await provider.search("q")
    assert provider._failure_count == 1
    assert provider.is_healthy() is True


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.parametrize("key", ["", "private-key"])
async def test_exhausted_status_redacts_query_and_key(status, key):
    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        return httpx2.Response(status, text="private-query")

    provider = YouComSearchProvider(
        key,
        http_settings=HttpSettings(retries=1, backoff_base_seconds=0),
        transport=httpx2.MockTransport(handler),
    )
    limited = status == 429 and not key
    expected = "100 queries a day" if limited else f"HTTP {status}"
    with pytest.raises(WebSearchError, match=expected) as error:
        await provider.search("private-query")
    assert attempts == 2
    assert provider._failure_count == 1
    assert "private-query" not in str(error.value)
    assert "private-key" not in str(error.value)
    assert ("YDC_API_KEY" in str(error.value)) == limited


@pytest.mark.parametrize(
    "status,reply",
    [
        # Captured from the live server, which answers a rate limit with HTTP 200.
        (200, _CAPTURED["rate_limited"]),
        # The limit reply that You.com's own keyless client handles, see
        # https://github.com/youdotcom-oss/convex-youcom-search
        (402, _tool_error("Error: Free tier limit exceeded. Upgrade at: ...")),
        (200, _tool_error("Error: Free tier limit exceeded. Upgrade at: ...")),
    ],
)
async def test_free_limit_names_the_limit_and_the_ways_round_it(status, reply):
    provider = _provider(lambda request: _json(reply, status))

    with pytest.raises(WebSearchError) as error:
        await provider.search("private-query")

    message = str(error.value)
    assert isinstance(error.value, SearchLimitError)
    assert "100 queries a day" in message
    assert "YDC_API_KEY" in message
    assert "RESEARCH_SEARCH_BACKEND=exa" in message
    assert "EXA_API_KEY" in message
    assert "private-query" not in message
    assert provider._failure_count == 1


async def test_rate_limited_tool_reply_is_retried_like_any_http_429():
    replies = iter([_CAPTURED["rate_limited"], _CAPTURED["search"]])
    provider = YouComSearchProvider(
        settings=ResearchSettings(),
        http_settings=HttpSettings(retries=1, backoff_base_seconds=0),
        transport=httpx2.MockTransport(lambda request: _json(next(replies))),
    )

    assert len(await provider.search("q")) == 3
    assert provider._failure_count == 0


async def test_keyless_failures_open_the_youcom_breaker():
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        return _json(_CAPTURED["rate_limited"])

    settings = ResearchSettings(search_circuit_breaker_failure_threshold=2)
    for _ in range(2):
        with pytest.raises(SearchLimitError):
            await _provider(handler, settings=settings).search("q")

    assert get_breaker("youcom_search").state == "open"
    with pytest.raises(WebSearchError, match="'youcom_search' is open"):
        await _provider(handler, settings=settings).search("q")
    assert calls == 2


async def test_keyless_timeout_covers_connecting(monkeypatch):
    """The request is the whole exchange, so a server that never accepts the
    connection runs into the same query timeout."""

    async def never_connects(request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(30)
        raise AssertionError("not reached")

    provider = _provider(never_connects)
    monkeypatch.setattr(provider, "_calculate_timeout", lambda *_: 0.05)

    with pytest.raises(WebSearchError, match="timed out"):
        await provider.search("q")
    assert provider._failure_count == 1


async def test_failed_multi_provider_search_is_logged_without_the_query(caplog):
    provider = _provider(lambda request: httpx2.Response(500))

    assert await provider.search_multiple_providers(["private-query"]) == {"exa": []}

    assert "Search failed for provider" in caplog.text
    assert "private-query" not in caplog.text


async def test_repeated_keyless_failures_disable_the_provider():
    provider = _provider(lambda request: _json(_tool_error("broken")))
    for _ in range(6):
        with pytest.raises(WebSearchError):
            await provider.search("q")

    assert provider.is_healthy() is False
    with pytest.raises(WebSearchError, match="disabled due to repeated failures"):
        await provider.search("q")


@pytest.mark.parametrize(
    "handler",
    [
        lambda request: _json(_CAPTURED["search"]),
        lambda request: _json(_CAPTURED["rate_limited"]),
        lambda request: _json(_tool_error("no results for private-query")),
        lambda request: httpx2.Response(500, text="private-query"),
        lambda request: httpx2.Response(200, text="private-query"),
    ],
)
async def test_query_stays_out_of_every_log(caplog, handler):
    with caplog.at_level(logging.DEBUG):
        try:
            await _provider(handler).search("private-query")
        except WebSearchError:
            pass

    assert caplog.records
    assert "private-query" not in caplog.text


async def test_non_json_response():
    with pytest.raises(WebSearchError, match="non-JSON"):
        await _provider(lambda request: httpx2.Response(200, text="oops")).search("q")


@pytest.mark.parametrize(
    "date,expected",
    [
        ("2026-01-02T12:00:00+03:00", "2026-01-02T12:00:00+03:00"),
        ("invalid", ""),
    ],
)
async def test_publication_date(date, expected):
    item = {"url": "https://example.com", "page_age": date}
    provider = _provider(lambda request: _mcp({"results": {"news": [item]}}))
    result = await provider.search("q")
    assert result[0]["published_date"] == expected
