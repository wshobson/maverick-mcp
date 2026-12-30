# Deep Research Feature

This is the canonical deep-research documentation for `maverick.research`,
the phase 7 domain port. It describes the 3 `research_*` MCP tools
registered from `maverick/research/tools.py`, the BYOK LLM configuration
they depend on, and what changed from the legacy `agents_*`/`research_*`
surface.

## Overview

The deep research feature runs web-search-backed financial research using a
sequential LangGraph workflow: plan the query, search the web (Exa, You.com, SearchApi,
or a self-hosted SearXNG instance), validate and score sources, synthesize
findings with a configured LLM, and return a structured report with
citations. It is designed for local educational analysis and should always
communicate uncertainty, cite sources where applicable, and avoid presenting
generated conclusions as financial advice.

The research surface lives behind the optional `[research]` dependency
extra (`langchain-anthropic`, `langchain-core`, `langchain-openai`,
`langgraph`, `exa-py`). On a base install with the extra
absent, the server still boots cleanly and registers **zero** `research_*`
tools -- see [Installation](#installation) below.

### Key features

- Comprehensive research over companies, sectors, market topics, and news.
- Persona-aware framing for conservative, moderate, aggressive, and
  day-trader analysis modes.
- Exa, You.com, SearchApi, or SearXNG web search with financial-domain scoring
  (credibility, relevance, authoritativeness) and circuit-breaker protection
  via `maverick.platform.http`.
- Depth-scaled timeouts (`basic`/`standard`/`comprehensive`/`exhaustive`),
  each with its own budget and source count.
- BYOK LLM configuration: bring your own provider/key rather than relying on
  a hardcoded or auto-detected vendor.

### Not in this surface

- **The `agents_*` orchestration tools** (supervisor routing, streaming,
  multi-agent compare, persona compare, agent listing) do not port. They
  were multi-agent UX built on OpenRouter per-task model routing, which the
  BYOK "one explicit configuration" decision removes -- and an MCP client
  (Claude Desktop, Claude Code, etc.) already provides the orchestration
  layer natively on top of the three tools below. `persona` survives as a
  plain parameter instead.
- **Conversation memory / checkpointing** does not port. Session-scoped
  conversation memory belongs to the MCP client, not the server; the legacy
  `maverick_mcp/memory/` checkpoint stores were not ported and were deleted
  with the rest of `maverick_mcp/` at the v1.0 cutover.
- **`research_search_financial_news`** does not port as a standalone tool;
  news search is folded into the three surviving tools' underlying search
  step, not exposed as its own call.
- **Tavily search** does not port. `TavilySearchProvider` was never
  instantiated in the legacy code (`tavily` was never even a declared
  dependency) -- the search providers are Exa (the default), SearXNG,
  You.com, and SearchApi.
- **The parallel multi-agent orchestrator** (concurrent subagent execution,
  cross-agent result reconciliation) does not port. The sequential graph is
  what a single-model, single-request MCP tool call needs. The subagent
  *specializations* it invoked (fundamental, technical, sentiment,
  competitive) do port, and the fundamental, sentiment, and competitive
  ones are wired into the sequential graph's specialized-analysis branch
  instead. The technical one is ported but, as in legacy, the graph's
  routing step never selects it.
- **Vector store research caching** does not port; it was a legacy
  `maverick_mcp` persistence layer, not research-domain logic.

## Installation

The core install has no research tools. Install the extra to enable all 3:

```bash
uv sync --extra research
```

or, from PyPI:

```bash
pip install "maverick-stock-mcp[research]"
```

If the extra is absent, `maverick.research.tools.register()` logs one clear
warning and registers zero tools -- the server boots normally with no
traceback either way. `import maverick.research` itself always succeeds on
a base install: payload types, settings, and tool wiring are importable
without the extra; only the langchain/langgraph/exa-py-backed members
(`ResearchService`, `DeepResearchAgent`, `ContentAnalyzer`,
`ExaSearchProvider`, ...) raise a clear `ImportError` naming the extra if
accessed without it installed.

## Configuration

Research needs two independent things configured: a search backend (Exa by
default, a self-hosted SearXNG instance, You.com, or SearchApi) and a BYOK LLM. Both are checked at call time; a tool call fails fast with a
clear error naming exactly what to set if either is missing.

### Search backend

The default backend is Exa:

```bash
EXA_API_KEY=your_exa_key
```

To use a self-hosted SearXNG instance instead, with no API key, select the
backend and point it at the instance:

```bash
RESEARCH_SEARCH_BACKEND=searxng
SEARXNG_BASE_URL=http://localhost:8080
```

The instance must serve the JSON API. Most SearXNG installs ship with it
disabled; enable it in the instance's `settings.yml`:

```yaml
search:
  formats:
    - html
    - json
```

A 403 from the instance is reported by the research tools with that
instruction. SearXNG returns result snippets rather than page text, so
`raw_content` equals `content` for its results.

To use You.com instead, select the backend. It works with no key and no
account, up to 100 queries a day:

```bash
RESEARCH_SEARCH_BACKEND=youcom
# Optional: higher limits through the keyed Web Search API
# YDC_API_KEY=your_you_com_api_key
```

Without `YDC_API_KEY`, searches call the `you-search` tool on You.com's
[free MCP server](https://you.com/docs/agents/mcp-server.md),
`https://api.you.com/mcp/free`. You.com limits it to 100 queries a day, and one
research call uses several: from 1 at `basic` depth to 5 at `exhaustive`, plus 5
more when the specialized analysis step runs. When You.com refuses a search
because of the limit and nothing else was found, the tool returns an error that
says so and lists the options: wait, set `YDC_API_KEY`, or switch to Exa.

With `YDC_API_KEY`, searches go to `POST https://ydc-index.io/v1/search` with an
`X-API-Key` header. Keys are at [you.com/platform](https://you.com/platform).

Your search queries go to You.com only when you select this backend; it is never
a fallback for a missing Exa key. Requests without a key carry the query, the
result count, and the search window, with no user, project, or install
identifier, and MaverickMCP does not log the query. Results carry the page
description plus snippets as `content` (`raw_content` equals `content`).

To use Google results from [SearchApi](https://www.searchapi.io/docs/google)
instead, select the backend and set its key:

```bash
RESEARCH_SEARCH_BACKEND=searchapi
SEARCHAPI_API_KEY=your_searchapi_api_key
```

Each search reads one Google page, about ten results, and sends SearchApi the
query and the search window. Results carry the Google snippet as `content`
(`raw_content` equals `content`). Google returns some links as
`google.com/goto` redirects. Those stay as the citation URL, with the
publisher's domain added to the title and used to score the source.

The selected backend is the one "is research configured" gate for search:
`EXA_API_KEY` for Exa, `SEARXNG_BASE_URL` for SearXNG,
`SEARCHAPI_API_KEY` for SearchApi, and nothing for You.com.

### Search window

A `timeframe` passed to a tool limits the search to pages published in that
window. `research_analyze_sentiment` always applies one, `1w` by default. The
accepted values are `1d`, `7d`, `1w`, `30d`, `1m`, `3m` and `1y`; any other value,
including one set through `RESEARCH_DEFAULT_TIMEFRAME`, returns an error.

- **Exa** drops pages with no known publish date once a window is set. When no
  `timeframe` is passed, comprehensive and company research therefore search
  without a date filter.
- **SearXNG** maps the window to its own ranges (`1m` becomes `month`) and falls
  back to `RESEARCH_DEFAULT_TIMEFRAME` when none is passed. It has no range for
  `3m`, so that search is not filtered.
- **You.com** maps the window to its own `freshness` values, with the same
  fallback and the same gap for `3m`.
- **SearchApi** has a filter for every accepted window, `3m` included, with the
  same fallback.

`timeframe` in the result's metadata names the window the search applied. It is
`null` when the search covered all dates.

### BYOK LLM

`maverick.platform.llm` (added in this phase, shared by `research_*` and
`backtesting_parse_strategy`) replaces the legacy five-vendor
auto-detection surface (`llm_factory.get_llm()`) with one explicit,
fail-fast configuration:

```bash
LLM_PROVIDER=anthropic          # one of: openai, anthropic, openrouter, openai_compatible
LLM_API_KEY=your_llm_api_key
LLM_MODEL=claude-sonnet-4-6
LLM_BASE_URL=                   # required for openai_compatible; defaults to
                                 # https://openrouter.ai/api/v1 for openrouter
# LLM_TEMPERATURE=1.0           # optional explicit override; otherwise omitted
```

- `LLM_PROVIDER` unset means "no LLM configured" -- `research_*` tools
  return a typed configuration error naming `LLM_PROVIDER`/`LLM_API_KEY`/
  `LLM_MODEL` rather than silently picking a vendor.
- Once `LLM_PROVIDER` is set, `LLM_API_KEY` and `LLM_MODEL` are required;
  missing either raises a `ValueError` naming the specific missing
  variable, at settings-construction time, not deep inside a tool call.
- The langchain provider class (`ChatAnthropic` for `anthropic`,
  `ChatOpenAI` for `openai`/`openrouter`/`openai_compatible`, since all
  three speak the OpenAI wire protocol) is imported lazily inside
  `get_llm()`, so `maverick.platform` stays importable with no `langchain*`
  package installed.
- An unset or blank `LLM_TEMPERATURE` omits the parameter from SDK requests,
  so the selected provider and model choose their default. This replaces the
  previous forced `0.0`. An explicit value is forwarded unchanged, including
  when an OpenAI-protocol client would otherwise remove it for a model family.
  The provider can reject unsupported values, and that error is returned rather
  than silently replacing the setting. Unset `LLM_TEMPERATURE` to use the
  default. Check the current
  [Anthropic Messages API](https://platform.claude.com/docs/en/api/messages/create)
  or [OpenAI parameter guidance](https://developers.openai.com/api/docs/guides/latest-model)
  before setting an override. Some reasoning configurations reject it.


BYOK settings design adapted from PR #132 by ne0ark (credit preserved in
`maverick/platform/llm.py`'s module docstring).

Research should degrade gracefully when unconfigured: each tool returns a
`{"status": "error", "error": ...}` payload instead of raising. Unit tests
mock external providers and the LLM entirely; there is no live-network or
live-API-key test coverage.

## MCP Tools

Registered research tools (`readOnlyHint: true`, `openWorldHint: true` --
every call reaches an external service: the configured search backend and
the configured BYOK LLM):

`persona` and `research_scope` accept the values listed below in any letter case.
Any other value returns an error that lists them.

### `research_run_comprehensive`

Run comprehensive web-search-backed research on a financial topic.

**Parameters**:
- `query` (str, required)
- `persona` (str, optional): `conservative`, `moderate`, `aggressive`, or
  `day_trader`
- `research_scope` (str, optional): `basic`, `standard`, `comprehensive`,
  or `exhaustive` (default: `standard`)
- `max_sources` (int, optional): limit on the sources read, see
  [Limiting the sources read](#limiting-the-sources-read)
- `timeframe` (str, optional): `1d`, `1w`, `1m`, `3m`, `1y`. When omitted, Exa
  applies no date filter, and SearXNG, You.com, and SearchApi use
  `RESEARCH_DEFAULT_TIMEFRAME`; see [Search window](#search-window)

### `research_analyze_company`

Run comprehensive research on a specific company.

**Parameters**:
- `symbol` (str, required)
- `include_competitive_analysis` (bool, default: `false`)
- `persona` (str, optional)

Runs at a fixed `standard` depth with a 10-source budget -- matching the legacy
`company_comprehensive_research` override behavior. It takes no `timeframe`;
[Search window](#search-window) describes what the search applies.

### `research_analyze_sentiment`

Analyze market sentiment for a specific topic or sector.

**Parameters**:
- `topic` (str, required)
- `timeframe` (str, optional, default: `1w`): see [Search window](#search-window)
- `persona` (str, optional)

Runs at a fixed `basic` depth, 8-source budget -- matching the legacy
`analyze_market_sentiment` override behavior.

### Limiting the sources read

Each source read is one LLM call. `research_scope` sets how many the main
searches may use (`basic` 3, `standard` 5, `comprehensive` 10, `exhaustive` 15).
The extra searches add up to 5 more sources for competitors, and up to 10 more for
sentiment and the `day_trader` persona.

`max_sources` limits the total, extra searches included. It cannot raise the
number a scope allows. The main searches are served first, and extra searches run
only if a page they find can still be read. `RESEARCH_DEFAULT_MAX_SOURCES` sets a
limit for calls that pass none. The company and sentiment tools have fixed limits
of 10 and 8.

`max_sources_requested` and `max_sources_optimized` in the metadata both hold the
limit that applied, or `null` when there was none.

### Response shape

All three tools return the same envelope pattern on success -- a typed
result whose `model_dump(mode="json")` becomes the payload, with a
`"status": "success"` key merged in -- and `"status": "error"` with an
`"error"` message on any failure. Research-level failures (unconfigured
search or LLM, timeout, or an agent error) come back as a typed
`ResearchError` dump, so they also carry `"success": false`, `error_type`,
`request_id`, and `timestamp` (configuration and timeout errors add
`details`, and timeouts add `suggestions`); only an unexpected exception
yields the bare `{"status": "error", "error": "..."}`. None of the three
persist anything server-side.

Every successful envelope includes top-level `citations`. Entries can be typed
source citations or supplied dictionaries, including minimal `{url, date}`
entries. Order, duplicates, and supplied metadata are preserved.

If searches produce no usable sources or every source fails validation, the
server returns `success: false`, `status: error`, and
`error_type: insufficient_evidence`, with request diagnostics. Final synthesis
does not run. This error describes absent evidence, not a negative finding about
the requested company or sector. If a search provider's usage limit is the
cause, the message names the limit instead. An injected report may still have an empty
citation list; citations alone are not the graph's source-validation check.

## Workflow

1. Validate configuration (required search settings for Exa, SearXNG, or
   SearchApi, optional key for You.com, then the BYOK LLM); fail fast with a typed error
   naming what's missing.
2. Resolve persona, research depth, and timeframe (fixed overrides for the
   company/sentiment tools; caller-supplied for comprehensive research).
3. Build a `DeepResearchAgent` and run its LangGraph workflow under
   `asyncio.wait_for` with a depth-appropriate timeout.
4. The graph plans search queries, searches with the configured backend,
   validates and scores sources (credibility, relevance, financial
   relevance, domain authoritativeness), optionally routes to a specialized
   subagent (fundamental/sentiment/competitive), and synthesizes findings
   with the configured LLM. The subagent's sources join the main ones before
   validation, so they count in the summary, sentiment, confidence, and
   citations. Pages the main searches already found are not read twice, and the
   listed insights, risks, and opportunities take turns between sources.
   The company tool selects the competitive branch when
   `include_competitive_analysis=true`.
5. Adapt the typed `ResearchReport` into the tool-facing envelope (or a
   typed timeout/execution error) and return it with citations, confidence
   score, and source diversity.

## Testing

All `tests/research/` coverage is fully mocked -- no network calls, no real
API keys, ever. Search results are faked at the provider boundary; the LLM
is faked with a scripted chat model double. See
`tests/research/conftest.py` for the settings-reset fixture pattern (circuit
breakers, research settings, LLM settings, and market-data settings
singletons all reset per test, and the research and BYOK environment
variables are scrubbed first, so a shell that exports a real `EXA_API_KEY`
cannot make a unit test call Exa).
