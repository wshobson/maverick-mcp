"""SearchApi web search provider: an opt-in, keyed Google Search backend for the research tools. Third-layer sibling: imports platform, config, and the provider base.

One request per search: `GET https://www.searchapi.io/api/v1/search` with
`engine=google` and the key in an `Authorization: Bearer` header
(https://www.searchapi.io/docs/google). The API has no result-count parameter:
one search returns one Google page, about ten results.

Two things are specific to this API:

- Only the fields named in `_normalize_response` are read. Responses also carry
  favicons and thumbnails as base64 data URIs, which must not reach the LLM.
- Google hands out some links as `google.com/goto?...` redirects, marked by a
  `link_token`. The redirect stays as the citation `url`, because it is the only
  link available, and the publisher that the API reports in `domain` is used for
  scoring, added to the title, and passed on as `publisher_url`.

Requests go through `maverick.platform.http.request_resilient`, so the shared
per-name rate limiter, circuit breaker, and retry policy apply, with the
breaker thresholds taken from `ResearchSettings` exactly as `exa.py` and
`searxng.py` do. Results normalize to the dict shape `ExaSearchProvider`
returns so the research agents cannot tell the backends apart.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx2

from maverick.platform.config import HttpSettings, get_platform_settings
from maverick.platform.http import CircuitOpenError, create_client, request_resilient
from maverick.research.config import ResearchSettings
from maverick.research.providers.base import WebSearchError, WebSearchProvider
from maverick.research.providers.scoring import (
    extract_domain,
    financial_relevance,
    is_authoritative_source,
)

logger = logging.getLogger(__name__)

SEARCHAPI_URL = "https://www.searchapi.io/api/v1/search"

_BREAKER_NAME = "searchapi_search"
_CONTENT_CHARS = 2000
_DEFAULT_SCORE = 0.7

# Sent with HTTP 200 and status "Success" when Google has no matches.
_NO_RESULTS = "Google didn't return any results."

# SearchApi `time_period` values keyed by the research timeframe strings the
# service passes around (`ResearchSettings.default_timeframe` and friends).
_TIME_PERIODS = {
    "1d": "last_day",
    "7d": "last_week",
    "1w": "last_week",
    "30d": "last_month",
    "1m": "last_month",
    "1y": "last_year",
}

_RELATIVE_DATE = re.compile(r"(\d+) (minute|hour|day|week)s? ago")


def _iso_date(value: Any) -> str:
    """Convert a Google result date (`"Nov 1, 2026"`, `"3 days ago"`) to ISO 8601,
    or return `""` when it is missing or in another form."""
    text = str(value or "").strip()
    if match := _RELATIVE_DATE.fullmatch(text):
        age = timedelta(**{f"{match[2]}s": int(match[1])})
        return (datetime.now(UTC) - age).isoformat(timespec="seconds")
    try:
        return datetime.strptime(text, "%b %d, %Y").replace(tzinfo=UTC).isoformat()
    except ValueError:
        return ""


class SearchApiProvider(WebSearchProvider):
    """Search provider backed by SearchApi's Google Search engine."""

    def __init__(
        self,
        api_key: str,
        *,
        settings: ResearchSettings | None = None,
        timeframe: str | None = None,
        http_settings: HttpSettings | None = None,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(api_key.strip(), settings=settings)
        self.timeframe = timeframe
        self._http_settings = http_settings
        self._transport = transport
        logger.info("Initialized SearchApiProvider")

    def _request_settings(self, timeout_seconds: float) -> HttpSettings:
        """Per-search HTTP settings: the platform's retry and rate policy, the
        research breaker thresholds, and the adaptive per-query timeout."""
        base = self._http_settings or get_platform_settings().http
        return HttpSettings(
            timeout_seconds=timeout_seconds,
            retries=base.retries,
            backoff_base_seconds=base.backoff_base_seconds,
            rate_limit_per_second=base.rate_limit_per_second,
            breaker_failure_threshold=self._settings.search_circuit_breaker_failure_threshold,
            breaker_recovery_seconds=self._settings.search_circuit_breaker_recovery_seconds,
        )

    def _window_params(self) -> dict[str, str]:
        """Return the date filter for `timeframe`: a named period, or a start date
        for a window that has no name (`"3m"`)."""
        if self.timeframe is None:
            return {}
        period = _TIME_PERIODS.get(self.timeframe.strip().lower())
        if period is not None:
            return {"time_period": period}
        start = self._timeframe_to_date(self.timeframe)
        if start is None:
            return {}
        return {"time_period_min": date.fromisoformat(start).strftime("%m/%d/%Y")}

    async def search(
        self, query: str, num_results: int = 10, timeout_budget: float | None = None
    ) -> list[dict[str, Any]]:
        """Search Google and return results in the shared provider shape."""
        if not self.is_healthy():
            logger.warning("SearchApi provider is unhealthy - skipping search")
            raise WebSearchError("SearchApi provider disabled due to repeated failures")

        search_timeout = self._calculate_timeout(query, timeout_budget)
        http_settings = self._request_settings(search_timeout)

        try:
            async with create_client(
                http_settings, transport=self._transport
            ) as client:
                response = await asyncio.wait_for(
                    request_resilient(
                        _BREAKER_NAME,
                        client,
                        "GET",
                        SEARCHAPI_URL,
                        settings=http_settings,
                        params={
                            "engine": "google",
                            "q": query,
                            **self._window_params(),
                        },
                        headers={
                            "Accept": "application/json",
                            "Authorization": f"Bearer {self.api_key}",
                        },
                    ),
                    timeout=search_timeout,
                )
            results = self._normalize_response(response)[:num_results]
        except TimeoutError:
            self._record_failure("timeout")
            raise WebSearchError(
                f"SearchApi search timed out after {search_timeout:.1f} seconds"
            )
        except httpx2.HTTPStatusError as exc:
            self._record_failure("error")
            raise WebSearchError(
                f"SearchApi returned HTTP {exc.response.status_code}"
            ) from None
        except CircuitOpenError as e:
            self._record_failure("error")
            raise WebSearchError(f"SearchApi search failed: {e}") from e
        except WebSearchError:
            self._record_failure("error")
            raise
        except Exception as e:
            # The type only: a transport error's text can hold the request.
            self._record_failure("error")
            raise WebSearchError(
                f"SearchApi search failed: {type(e).__name__}"
            ) from None

        self._record_success()
        return results

    def _normalize_response(self, response: httpx2.Response) -> list[dict[str, Any]]:
        """Convert a SearchApi response into the shared result shape.

        Error text never quotes the server, whose messages can repeat the query.
        """
        if response.status_code == 401:
            raise WebSearchError("SearchApi rejected SEARCHAPI_API_KEY (HTTP 401)")
        if response.status_code >= 400:
            raise WebSearchError(f"SearchApi returned HTTP {response.status_code}")
        try:
            payload = response.json()
        except ValueError:
            raise WebSearchError("SearchApi returned a non-JSON response") from None
        metadata = payload.get("search_metadata") if isinstance(payload, dict) else None
        if not isinstance(metadata, dict) or metadata.get("status") != "Success":
            raise WebSearchError("SearchApi did not complete the search")
        if payload.get("error") not in (None, "", _NO_RESULTS):
            raise WebSearchError("SearchApi reported a search error")
        items = payload.get("organic_results", [])
        if not isinstance(items, list):
            raise WebSearchError("SearchApi returned malformed results")

        results: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            url = str(item.get("link") or "")
            if not url:
                continue
            title = str(item.get("title") or "No Title")
            content = str(item.get("snippet") or "")[:_CONTENT_CHARS]
            published_date = _iso_date(item.get("date"))
            result: dict[str, Any] = {}
            source_url = url
            shown_title = title
            if item.get("link_token") and item.get("domain"):
                source_url = f"https://{item['domain']}/"
                shown_title = f"{title} ({item['domain']})"
                result["publisher_url"] = source_url
            result |= {
                "url": url,
                "title": shown_title,
                "content": content,
                "raw_content": content,
                "published_date": published_date,
                "score": _DEFAULT_SCORE,
                "financial_relevance": financial_relevance(
                    url=source_url,
                    text=content,
                    title=title,
                    published_date=published_date or None,
                ),
                "provider": "searchapi",
                "author": "",
                "domain": extract_domain(source_url),
                "is_authoritative": is_authoritative_source(source_url),
            }
            results.append(result)

        results.sort(key=lambda x: (x["financial_relevance"], x["score"]), reverse=True)
        return results
