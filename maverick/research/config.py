"""Research domain settings. Second layer: imports only types.

`exa_api_key` mirrors the legacy `ResearchSettings.exa_api_key`
(`maverick_mcp/config/settings.py:164-177`), read from `EXA_API_KEY` and
consumed as the sole "is research configured" gate
(`maverick_mcp/api/routers/research.py:567`:
`exa_available = bool(settings.research.exa_api_key)`). `None` means search
is not configured -- there is no other search-provider key in the surviving
three paths (`TavilySearchProvider` was deleted in Task 2 as a zero-caller).

The remaining defaults are the literals the three surviving research paths
honor in `maverick_mcp/api/routers/research.py`:

- `default_research_depth` ("standard"), `default_max_sources` (10),
  `default_timeframe` ("1m"): the `research_comprehensive_research` tool's
  own parameter defaults (lines 956-959), matching `ResearchRequest`'s
  (lines 45-54). `research_scope`/`timeframe` also match
  `comprehensive_research()`'s own signature defaults (lines 489, 491), but
  `max_sources` does not -- that function defaults to 15 (line 490). The
  tool wrapper always passes an explicit value
  (`max_sources=max_sources or 15`, line 1005); since the tool's own default
  (10) is truthy, that expression evaluates to 10 whenever the caller omits
  `max_sources`, so 15 is never actually exercised through the exposed tool
  and 10 is the correct value to pin here.
- `depth_timeout_seconds`: `_get_timeout_for_research_scope`'s
  `timeout_mapping` (lines 144-149), whose `240.0` fallback for an unknown
  scope (line 152) equals the "standard" entry, so no separate fallback
  field is needed.
- `company_research_depth`/`company_research_max_sources`/
  `company_research_timeframe`: the fixed overrides
  `company_comprehensive_research` passes into `comprehensive_research()`
  regardless of caller input (lines 798-804).
- `sentiment_research_depth`/`sentiment_research_max_sources`: the fixed
  overrides `analyze_market_sentiment` passes in (lines 889-894).
- `sentiment_default_timeframe`: `analyze_market_sentiment()`'s own
  `timeframe` default (line 860) -- distinct from `default_timeframe` above,
  since sentiment analysis defaults to a 1-week window rather than 1 month.

Numeric/enum defaults gain `RESEARCH_*` env overrides here as a modernization
convenience (matching the other domains' `config.py` conventions); the
legacy code itself has no environment variables for them beyond
`EXA_API_KEY`.

Task 4 (`maverick/research/providers/`) adds three fields carried over from
`maverick_mcp/config/settings.py`'s `PerformanceSettings` (read there via
`SEARCH_*` env vars, `settings.performance.search_*`), which is out of this
package's import reach:

- `search_circuit_breaker_failure_threshold` (default 8) and
  `search_circuit_breaker_recovery_seconds` (default 30.0): the
  "more tolerant" search-specific breaker knobs (`settings.py:765-782`),
  consumed by `ExaSearchProvider._search_with_strategy`'s
  `circuit_manager.get_or_create("exa_search", failure_threshold=..., recovery_timeout=...)`
  call (`maverick_mcp/agents/research/providers/exa.py:110-122`). The
  provider layer maps them onto `maverick.platform.http.get_breaker`'s
  `HttpSettings.breaker_failure_threshold`/`breaker_recovery_seconds`
  instead of porting a parallel circuit-breaker implementation -- see that
  module's docstring for the full comparison. `_seconds` (float) rather
  than legacy's `_timeout` (int) matches `HttpSettings.breaker_recovery_seconds`'s
  type.
- `search_timeout_failure_threshold` (default 12): the consecutive-timeout
  count after which `WebSearchProvider._record_failure` (`.../base.py:57-84`)
  marks a provider unhealthy -- distinct from the breaker fields above; this
  gates the provider's own `is_healthy()` flag, not `get_breaker`.
- `search_backend` (`RESEARCH_SEARCH_BACKEND`, default `exa`) and
  `searxng_base_url` (`SEARXNG_BASE_URL`): the 2026-09 SearXNG backend
  selection (#186). See `providers/searxng.py`.
- `ydc_api_key` (`YDC_API_KEY`): optional key for the `youcom` backend. The
  backend works without it on You.com's free MCP server (100 queries a day);
  with it, requests go to the keyed Web Search API. See `providers/youcom.py`.
"""

from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, field_validator

from maverick.platform.config import _clean_env, _env_float, _env_int, _env_str
from maverick.research.types import ResearchDepth

_DEPTH_TIMEOUT_SECONDS: dict[ResearchDepth, float] = {
    "basic": 120.0,
    "standard": 240.0,
    "comprehensive": 360.0,
    "exhaustive": 600.0,
}


def _resolve_exa_api_key() -> SecretStr | None:
    value = _clean_env("EXA_API_KEY")
    return SecretStr(value) if value is not None else None


def _resolve_ydc_api_key() -> SecretStr | None:
    value = _clean_env("YDC_API_KEY")
    return SecretStr(value) if value is not None else None


SearchBackend = Literal["exa", "searxng", "youcom"]
"""Which web search provider backs the research tools. `exa` needs `EXA_API_KEY`;
`searxng` needs `SEARXNG_BASE_URL` (a self-hosted instance with the JSON format
enabled) and no key; `youcom` needs nothing (keyless free tier) and uses
`YDC_API_KEY` when set."""


class ResearchSettings(BaseModel):
    exa_api_key: SecretStr | None = Field(default_factory=_resolve_exa_api_key)
    ydc_api_key: SecretStr | None = Field(default_factory=_resolve_ydc_api_key)
    search_backend: SearchBackend = Field(
        default_factory=lambda: _env_str("RESEARCH_SEARCH_BACKEND", "exa"),
        validate_default=True,
    )
    searxng_base_url: str | None = Field(
        default_factory=lambda: _clean_env("SEARXNG_BASE_URL"),
        validate_default=True,
    )

    @field_validator("searxng_base_url")
    @classmethod
    def _normalize_searxng_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")):
            raise ValueError("SEARXNG_BASE_URL must start with http:// or https://")
        return value

    default_research_depth: ResearchDepth = Field(
        default_factory=lambda: _env_str("RESEARCH_DEFAULT_DEPTH", "standard"),
        validate_default=True,
    )
    default_max_sources: int = Field(
        default_factory=lambda: _env_int("RESEARCH_DEFAULT_MAX_SOURCES", 10)
    )
    default_timeframe: str = Field(
        default_factory=lambda: _env_str("RESEARCH_DEFAULT_TIMEFRAME", "1m")
    )
    depth_timeout_seconds: dict[ResearchDepth, float] = Field(
        default_factory=lambda: dict(_DEPTH_TIMEOUT_SECONDS)
    )

    # Fixed overrides the two derived research paths pass into
    # `comprehensive_research()`, regardless of caller input.
    company_research_depth: ResearchDepth = "standard"
    company_research_max_sources: int = 10
    company_research_timeframe: str = "1m"

    sentiment_research_depth: ResearchDepth = "basic"
    sentiment_research_max_sources: int = 8
    sentiment_default_timeframe: str = Field(
        default_factory=lambda: _env_str("RESEARCH_SENTIMENT_DEFAULT_TIMEFRAME", "1w")
    )

    # Search-provider resilience knobs (Task 4) -- see module docstring.
    search_circuit_breaker_failure_threshold: int = Field(
        default_factory=lambda: _env_int(
            "RESEARCH_SEARCH_CIRCUIT_BREAKER_FAILURE_THRESHOLD", 8
        )
    )
    search_circuit_breaker_recovery_seconds: float = Field(
        default_factory=lambda: _env_float(
            "RESEARCH_SEARCH_CIRCUIT_BREAKER_RECOVERY_SECONDS", 30.0
        )
    )
    search_timeout_failure_threshold: int = Field(
        default_factory=lambda: _env_int(
            "RESEARCH_SEARCH_TIMEOUT_FAILURE_THRESHOLD", 12
        )
    )


@lru_cache(maxsize=1)
def get_research_settings() -> ResearchSettings:
    """Return the process-wide cached settings singleton."""
    return ResearchSettings()


def reset_research_settings() -> None:
    """Clear the cached settings singleton (for tests)."""
    get_research_settings.cache_clear()
