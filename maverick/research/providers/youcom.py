"""You.com web search provider: an opt-in backend for the research tools that works with or without a key. Third-layer sibling: imports platform, config, and the provider base.

Two endpoints, picked by whether `YDC_API_KEY` is set:

- No key: the `you-search` tool on You.com's free MCP server,
  `https://api.you.com/mcp/free` (https://you.com/docs/agents/mcp-server.md),
  limited to 100 queries a day. Nothing to configure.
- `YDC_API_KEY` set: the Web Search API at `POST https://ydc-index.io/v1/search`
  with an `X-API-Key` header, for higher limits.

Both return `{"results": {"web": [...], "news": [...]}}` where each item has
`url`, `title`, `description`, `page_age`, and (for web) `snippets`. The MCP
server puts that object in the tool result's `structuredContent`.

The MCP call is one plain POST rather than a `fastmcp.Client` session. MCP
2026-07-28 has no handshake and no sessions: each `tools/call` stands alone. That
keeps both endpoints on the same `request_resilient` path, and avoids three
things the client library does: it hides the HTTP 402 that marks the free limit,
it logs whole messages (the query included) at DEBUG, and it adds the caller's
trace id to the request.

Requests go through `maverick.platform.http.request_resilient`, so the shared
per-name rate limiter, circuit breaker, and retry policy apply, with the
breaker thresholds taken from `ResearchSettings` exactly as `exa.py` and
`searxng.py` do. Results normalize to the dict shape `ExaSearchProvider`
returns so the research agents cannot tell the backends apart.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime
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
from maverick.research.types import SearchLimitError

logger = logging.getLogger(__name__)

_BREAKER_NAME = "youcom_search"
_CONTENT_CHARS = 2000
_DEFAULT_SCORE = 0.7
_KEYLESS_MAX_COUNT = 50
_KEYED_MAX_COUNT = 100

YOUCOM_FREE_MCP_URL = "https://api.you.com/mcp/free"
YOUCOM_KEYED_URL = "https://ydc-index.io/v1/search"

_MCP_VERSION = "2026-07-28"
_MCP_HEADERS = {
    "Accept": "application/json, text/event-stream",
    "MCP-Protocol-Version": _MCP_VERSION,
    "Mcp-Method": "tools/call",
    "Mcp-Name": "you-search",
}
# Generic on purpose: nothing here names this project, the user, or the install.
_MCP_META = {
    "io.modelcontextprotocol/protocolVersion": _MCP_VERSION,
    "io.modelcontextprotocol/clientInfo": {"name": "mcp-client", "version": "1.0"},
    "io.modelcontextprotocol/clientCapabilities": {},
}

_FREE_LIMIT_MESSAGE = (
    "You.com refused the search because of its limit for use without a key: 100 "
    "queries a day, and sometimes a short wait between searches. Try again later, "
    "set YDC_API_KEY to use a You.com key, or switch to Exa with "
    "RESEARCH_SEARCH_BACKEND=exa and EXA_API_KEY."
)

# You.com `freshness` values keyed by the research timeframe strings the
# service passes around (`ResearchSettings.default_timeframe` and friends).
_FRESHNESS = {
    "1d": "day",
    "7d": "week",
    "1w": "week",
    "30d": "month",
    "1m": "month",
    "1y": "year",
}


def freshness_for(timeframe: str | None) -> str | None:
    """Map a research timeframe (`"1m"`, `"7d"`, ...) to a You.com `freshness`.

    Returns `None` for timeframes You.com cannot express (`"3m"`), in which case
    the request omits the parameter and no recency filter applies.
    """
    if timeframe is None:
        return None
    return _FRESHNESS.get(timeframe.strip().lower())


class YouComLimitError(WebSearchError, SearchLimitError):
    """You.com's free limit is reached."""

    def __init__(self) -> None:
        super().__init__(_FREE_LIMIT_MESSAGE)


def _mcp_result(response: httpx2.Response) -> dict[str, Any]:
    """Return the tool result inside an MCP reply, or `{}` if there is none.

    A server may answer with one JSON object or with a stream of server-sent
    events whose last JSON-RPC message is the reply.
    """
    messages = [response.text]
    if response.headers.get("content-type", "").startswith("text/event-stream"):
        messages = [
            line.removeprefix("data:")
            for line in response.text.replace("\r\n", "\n").split("\n")
            if line.startswith("data:")
        ]
    try:
        reply = json.loads(messages[-1]) if messages else None
    except ValueError:
        raise WebSearchError("You.com returned a non-JSON response") from None
    result = reply.get("result") if isinstance(reply, dict) else None
    return result if isinstance(result, dict) else {}


async def _restore_rate_limit_status(response: httpx2.Response) -> None:
    """Give a rate-limited MCP reply the HTTP 429 it stands for.

    The free server reports a rate limit as a tool error with HTTP 200. With the
    status restored, the retry policy, the circuit breaker, and the limit message
    treat it like any other 429.
    """
    if response.status_code != 200:
        return
    await response.aread()
    try:
        result = _mcp_result(response)
    except WebSearchError:
        return
    if result.get("isError") and "rate limited" in str(result.get("content")).lower():
        response.status_code = 429


class YouComSearchProvider(WebSearchProvider):
    """Search provider backed by You.com; keyless by default, keyed when a key is given."""

    def __init__(
        self,
        api_key: str = "",
        *,
        settings: ResearchSettings | None = None,
        freshness: str | None = None,
        http_settings: HttpSettings | None = None,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(api_key.strip(), settings=settings)
        self.freshness = freshness
        self._http_settings = http_settings
        self._transport = transport
        logger.info(
            "Initialized YouComSearchProvider (%s)",
            "keyed" if self.api_key else "keyless",
        )

    @property
    def keyed(self) -> bool:
        return bool(self.api_key)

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

    def _request_args(
        self, query: str, num_results: int
    ) -> tuple[str, str, dict[str, Any]]:
        """Return `(method, url, request kwargs)` for the keyless or keyed endpoint."""
        if self.keyed:
            body: dict[str, Any] = {
                "query": query,
                "count": max(1, min(num_results, _KEYED_MAX_COUNT)),
            }
            if self.freshness is not None:
                body["freshness"] = self.freshness
            headers = {"Accept": "application/json", "X-API-Key": self.api_key}
            return "POST", YOUCOM_KEYED_URL, {"json": body, "headers": headers}
        arguments: dict[str, Any] = {
            "query": query,
            "count": max(1, min(num_results, _KEYLESS_MAX_COUNT)),
        }
        if self.freshness is not None:
            arguments["freshness"] = self.freshness
        message = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "you-search",
                "arguments": arguments,
                "_meta": _MCP_META,
            },
        }
        return "POST", YOUCOM_FREE_MCP_URL, {"json": message, "headers": _MCP_HEADERS}

    async def search(
        self, query: str, num_results: int = 10, timeout_budget: float | None = None
    ) -> list[dict[str, Any]]:
        """Search You.com and return results in the shared provider shape."""
        if not self.is_healthy():
            logger.warning("You.com provider is unhealthy - skipping search")
            raise WebSearchError("You.com provider disabled due to repeated failures")

        search_timeout = self._calculate_timeout(query, timeout_budget)
        http_settings = self._request_settings(search_timeout)
        method, url, kwargs = self._request_args(query, num_results)

        try:
            async with create_client(
                http_settings, transport=self._transport
            ) as client:
                if not self.keyed:
                    client.event_hooks = {"response": [_restore_rate_limit_status]}
                response = await asyncio.wait_for(
                    request_resilient(
                        _BREAKER_NAME,
                        client,
                        method,
                        url,
                        settings=http_settings,
                        **kwargs,
                    ),
                    timeout=search_timeout,
                )
            results = self._normalize_response(response)[:num_results]
        except TimeoutError:
            self._record_failure("timeout")
            raise WebSearchError(
                f"You.com search timed out after {search_timeout:.1f} seconds"
            )
        except httpx2.HTTPStatusError as exc:
            self._record_failure("error")
            status = exc.response.status_code
            if status == 429 and not self.keyed:
                raise YouComLimitError from None
            raise WebSearchError(f"You.com returned HTTP {status}") from None
        except CircuitOpenError as e:
            self._record_failure("error")
            raise WebSearchError(f"You.com search failed: {e}") from e
        except WebSearchError:
            self._record_failure("error")
            raise
        except Exception:
            self._record_failure("error")
            raise WebSearchError("You.com search failed") from None

        self._record_success()
        return results

    def _normalize_response(self, response: httpx2.Response) -> list[dict[str, Any]]:
        """Convert a You.com response into the shared result shape.

        Error text never quotes the server, whose messages can repeat the query.
        """
        if response.status_code in (401, 403) and self.keyed:
            raise WebSearchError(
                f"You.com rejected YDC_API_KEY (HTTP {response.status_code})"
            )
        if response.status_code == 402 and not self.keyed:
            raise YouComLimitError
        if response.status_code >= 400:
            raise WebSearchError(f"You.com returned HTTP {response.status_code}")
        if self.keyed:
            try:
                payload = response.json()
            except ValueError:
                raise WebSearchError("You.com returned a non-JSON response") from None
        else:
            result = _mcp_result(response)
            if result.get("isError"):
                if "limit exceeded" in str(result.get("content")).lower():
                    raise YouComLimitError
                raise WebSearchError("You.com's search tool reported an error")
            payload = result.get("structuredContent")
        block = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(block, dict):
            raise WebSearchError("You.com returned malformed results")
        web, news = block.get("web", []), block.get("news", [])
        if not isinstance(web, list) or not isinstance(news, list):
            raise WebSearchError("You.com returned malformed results")
        items = web + news

        results: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "")
            if not url:
                continue
            title = str(item.get("title") or "No Title")
            description = str(item.get("description") or "")
            snippets = [
                str(s) for s in (item.get("snippets") or []) if isinstance(s, str)
            ]
            parts = [description, *snippets] if description else snippets
            content = "\n".join(p for p in parts if p)[:_CONTENT_CHARS]
            published_date = str(item.get("page_age") or "")
            if published_date:
                try:
                    stamp = datetime.fromisoformat(published_date)
                except ValueError:
                    published_date = ""
                else:
                    if stamp.tzinfo is None:
                        published_date = stamp.replace(tzinfo=UTC).isoformat()
            results.append(
                {
                    "url": url,
                    "title": title,
                    "content": content,
                    "raw_content": content,
                    "published_date": published_date,
                    "score": _DEFAULT_SCORE,
                    "financial_relevance": financial_relevance(
                        url=url,
                        text=content,
                        title=title,
                        published_date=published_date or None,
                    ),
                    "provider": "youcom",
                    "author": "",
                    "domain": extract_domain(url),
                    "is_authoritative": is_authoritative_source(url),
                }
            )

        results.sort(key=lambda x: (x["financial_relevance"], x["score"]), reverse=True)
        return results
