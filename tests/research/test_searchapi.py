"""Tests for `maverick.research.providers.searchapi`. No network: every request is
answered by an `httpx2.MockTransport` handed to the provider."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx2
import pytest

from maverick.platform.config import HttpSettings
from maverick.research.agents import synthesis
from maverick.research.config import ResearchSettings
from maverick.research.providers.base import WebSearchError
from maverick.research.providers.searchapi import SearchApiProvider

_KEY = "searchapi-test-key"
_IMAGE = "data:image/png;base64,iVBORw0KGgo="

# No retries, no backoff sleeps, no rate limiting: these tests cover the
# provider's own behavior, not the platform resilience policy.
_FAST_HTTP = HttpSettings(
    retries=0, backoff_base_seconds=0.0, rate_limit_per_second=1000.0
)

_DIRECT = {
    "position": 1,
    "title": "Apple 10-K annual report",
    "link": "https://www.sec.gov/apple-10k",
    "domain": "sec.gov",
    "snippet": "Annual revenue and cash flow.",
    "date": "Nov 1, 2026",
    "favicon": _IMAGE,
    "thumbnail": _IMAGE,
    "sitelinks": {"inline": [{"title": "Filings", "thumbnail": _IMAGE}]},
}
_REDIRECT = {
    "position": 2,
    "title": "Apple outlook",
    "link": "https://www.google.com/goto?url=abc",
    "link_token": "token",
    "domain": "reuters.com",
    "snippet": "Analysts expect growth.",
    "date": "3 days ago",
}


def _payload(*rows: Any, status: str = "Success", **extra: Any) -> dict[str, Any]:
    return {
        "search_metadata": {"status": status},
        "organic_results": list(rows),
        **extra,
    }


def _provider(handler: Any, **kwargs: Any) -> SearchApiProvider:
    return SearchApiProvider(
        _KEY,
        settings=ResearchSettings(),
        http_settings=_FAST_HTTP,
        transport=httpx2.MockTransport(handler),
        **kwargs,
    )


def _answering(payload: Any, status: int = 200) -> SearchApiProvider:
    return _provider(lambda _request: httpx2.Response(status, json=payload))


async def test_request_sends_the_query_and_keeps_the_key_out_of_the_url():
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=_payload(_DIRECT))

    await _provider(handler, timeframe="1m").search("AAPL earnings")

    (request,) = requests
    assert request.method == "GET"
    assert str(request.url).startswith("https://www.searchapi.io/api/v1/search?")
    assert dict(request.url.params) == {
        "engine": "google",
        "q": "AAPL earnings",
        "time_period": "last_month",
    }
    assert request.headers["authorization"] == f"Bearer {_KEY}"


@pytest.mark.parametrize(
    ("timeframe", "expected"),
    [
        (None, {}),
        ("1d", {"time_period": "last_day"}),
        ("7d", {"time_period": "last_week"}),
        ("1w", {"time_period": "last_week"}),
        ("30d", {"time_period": "last_month"}),
        ("1y", {"time_period": "last_year"}),
    ],
)
def test_named_windows(timeframe, expected):
    assert _provider(None, timeframe=timeframe)._window_params() == expected


def test_three_months_is_sent_as_a_start_date():
    params = _provider(None, timeframe="3m")._window_params()

    start = datetime.strptime(params.pop("time_period_min"), "%m/%d/%Y")
    assert params == {}
    assert 89 <= (datetime.now(UTC) - start.replace(tzinfo=UTC)).days <= 91


async def test_results_use_the_shared_shape():
    results = await _answering(_payload(_REDIRECT, _DIRECT)).search("AAPL")

    filing, news = results  # sorted by financial relevance
    assert filing["url"] == "https://www.sec.gov/apple-10k"
    assert filing["title"] == "Apple 10-K annual report"
    assert filing["content"] == filing["raw_content"] == "Annual revenue and cash flow."
    assert filing["published_date"] == "2026-11-01T00:00:00+00:00"
    assert filing["domain"] == "sec.gov"
    assert filing["provider"] == "searchapi"
    assert filing["is_authoritative"] is True
    assert "publisher_url" not in filing
    age = datetime.now(UTC) - datetime.fromisoformat(news["published_date"])
    assert timedelta(days=3) <= age < timedelta(days=3, minutes=1)


async def test_redirect_links_are_scored_by_publisher():
    (news,) = await _answering(_payload(_REDIRECT)).search("AAPL")

    assert news["url"] == "https://www.google.com/goto?url=abc"
    assert news["title"] == "Apple outlook (reuters.com)"
    assert news["domain"] == "reuters.com"
    assert news["is_authoritative"] is True

    direct = {**news, "url": "https://reuters.com/apple"}
    del direct["publisher_url"]
    assert synthesis.calculate_source_credibility(
        news
    ) == synthesis.calculate_source_credibility(direct)


async def test_domain_added_to_the_title_does_not_change_relevance():
    redirect = {**_REDIRECT, "title": "Company outlook", "domain": "sec.gov"}
    direct = {**redirect, "link": "https://sec.gov/"}
    del direct["link_token"]

    (shown,) = await _answering(_payload(redirect)).search("AAPL")
    (plain,) = await _answering(_payload(direct)).search("AAPL")

    assert shown["title"] == "Company outlook (sec.gov)"
    assert shown["financial_relevance"] == plain["financial_relevance"]


async def test_redirects_to_different_publishers_count_as_different_sources():
    other = {
        **_REDIRECT,
        "link": "https://www.google.com/goto?url=x",
        "domain": "ft.com",
    }
    results = await _answering(_payload(_REDIRECT, other)).search("AAPL")

    assert synthesis.calculate_source_diversity(results) == 1.0
    one_domain = [{**r, "publisher_url": "https://ft.com/"} for r in results]
    assert synthesis.calculate_research_confidence(
        results
    ) > synthesis.calculate_research_confidence(one_domain)


async def test_base64_images_never_reach_the_results():
    results = await _answering(_payload(_DIRECT, _REDIRECT)).search("AAPL")

    assert len(results) == 2
    assert "data:image" not in json.dumps(results)


async def test_num_results_and_rows_without_a_link():
    rows = [{"title": "No link"}, "not a row", _DIRECT, _REDIRECT]

    assert len(await _answering(_payload(*rows)).search("AAPL")) == 2
    assert len(await _answering(_payload(*rows)).search("AAPL", num_results=1)) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {
            "search_metadata": {"status": "Success"},
            "error": "Google didn't return any results.",
        },
        {"search_metadata": {"status": "Success"}},
        _payload(),
    ],
)
async def test_no_matches_is_an_empty_list(payload):
    provider = _answering(payload)

    assert await provider.search("AAPL") == []
    assert provider.is_healthy() is True


@pytest.mark.parametrize(
    ("status", "payload", "message"),
    [
        (401, {"error": "Invalid API key."}, "rejected SEARCHAPI_API_KEY"),
        (400, {"error": "bad"}, "HTTP 400"),
        (429, {"error": "slow down"}, "HTTP 429"),
        (503, {"error": "down"}, "HTTP 503"),
        (200, _payload(error="Something broke for AAPL"), "reported a search error"),
        (200, _payload(status="Processing"), "did not complete"),
        (200, ["unexpected"], "did not complete"),
        (200, _payload() | {"organic_results": {}}, "malformed"),
    ],
)
async def test_failures_raise_and_never_look_like_no_results(status, payload, message):
    provider = _answering(payload, status)

    with pytest.raises(WebSearchError, match=message) as caught:
        await provider.search("AAPL")

    assert _KEY not in str(caught.value)
    assert "AAPL" not in str(caught.value)
    assert provider._failure_count == 1


async def test_non_json_reply():
    provider = _provider(lambda _request: httpx2.Response(200, text="<html>"))

    with pytest.raises(WebSearchError, match="non-JSON"):
        await provider.search("AAPL")


async def test_transport_errors_keep_the_request_out_of_the_message():
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError(f"no route for {request.url} {_KEY}")

    with pytest.raises(WebSearchError) as caught:
        await _provider(handler).search("AAPL")

    assert str(caught.value) == "SearchApi search failed: ConnectError"


async def test_slow_search_times_out(monkeypatch):
    async def handler(_request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(5)
        return httpx2.Response(200, json=_payload(_DIRECT))

    provider = _provider(handler)
    monkeypatch.setattr(provider, "_calculate_timeout", lambda *_args: 0.05)

    with pytest.raises(WebSearchError, match="timed out"):
        await provider.search("AAPL")
