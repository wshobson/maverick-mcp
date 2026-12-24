"""Every tool tells an AI client what it does, what each parameter means, and
how it behaves. The client sees nothing else before it picks a tool.
"""

import pytest
from fastmcp import Client

from maverick.backtesting import backtesting_extra_available
from maverick.research import research_extra_available
from maverick.server.assembly import build_server

# Tools that read or write only the local database. Every other tool can call
# an outside service (Yahoo, Finviz, a search provider, or a model provider).
LOCAL_TOOLS = frozenset(
    {
        "backtesting_list_strategies",
        "market_data_clear_market_cache",
        "market_data_get_chart_links",
        "portfolio_clear_portfolio",
        "portfolio_get_strategy_performance",
        "portfolio_journal_add_trade",
        "portfolio_journal_close_trade",
        "portfolio_journal_delete_trade",
        "portfolio_journal_list_trades",
        "portfolio_journal_review",
        "portfolio_journal_update_trade",
        "portfolio_remove_position",
        "portfolio_watchlist_add",
        "portfolio_watchlist_create",
        "portfolio_watchlist_delete",
        "portfolio_watchlist_list",
        "portfolio_watchlist_remove",
        "screening_get_all",
        "screening_get_bearish",
        "screening_get_bullish",
        "screening_get_by_criteria",
        "screening_get_supply_demand",
    }
)

DOMAINS = (
    "market_data",
    "screening",
    "portfolio",
    "technical",
    pytest.param(
        "backtesting",
        marks=pytest.mark.skipif(
            not backtesting_extra_available(), reason="[backtesting] not installed"
        ),
    ),
    pytest.param(
        "research",
        marks=pytest.mark.skipif(
            not research_extra_available(), reason="[research] not installed"
        ),
    ),
)


async def _tools(domain: str):
    async with Client(build_server()) as client:
        tools = [t for t in await client.list_tools() if t.name.startswith(domain)]
    assert tools
    return tools


@pytest.mark.parametrize("domain", DOMAINS)
async def test_every_parameter_has_a_description(domain):
    missing = [
        f"{tool.name}.{name}"
        for tool in await _tools(domain)
        for name, schema in tool.input_schema.get("properties", {}).items()
        if not schema.get("description", "").strip()
    ]
    assert missing == []


@pytest.mark.parametrize("domain", DOMAINS)
async def test_every_description_is_more_than_a_label(domain):
    """A purpose line alone does not say when to use a tool or what it returns."""
    short = {
        tool.name: len((tool.description or "").split())
        for tool in await _tools(domain)
        if len((tool.description or "").split()) < 30
    }
    assert short == {}


@pytest.mark.parametrize("domain", DOMAINS)
async def test_every_tool_has_a_written_title(domain):
    """FastMCP derives a title from the name, such as "Technical Get Rsi Analysis"."""
    derived = [
        tool.name
        for tool in await _tools(domain)
        if tool.title in (None, tool.name.replace("_", " ").title())
    ]
    assert derived == []


@pytest.mark.parametrize("domain", DOMAINS)
async def test_every_tool_states_its_behavior_hints(domain):
    for tool in await _tools(domain):
        hints = tool.annotations
        assert hints is not None, tool.name
        assert hints.read_only_hint is not None, tool.name
        assert hints.open_world_hint is (tool.name not in LOCAL_TOOLS), tool.name
        if not hints.read_only_hint:
            assert hints.destructive_hint is not None, tool.name
            assert hints.idempotent_hint is not None, tool.name


async def test_company_tools_list_their_allowed_values():
    tools = {tool.name: tool for tool in await _tools("market_data")}

    def allowed(tool, parameter):
        return tools[tool].input_schema["properties"][parameter]["enum"]

    assert allowed("market_data_get_options_chain", "option_type") == [
        "both",
        "calls",
        "puts",
    ]
    statements = "market_data_get_financial_statements"
    assert allowed(statements, "statement") == ["income", "balance", "cashflow"]
    assert allowed(statements, "period") == ["annual", "quarterly"]


async def test_titles_are_unique():
    async with Client(build_server()) as client:
        titles = [tool.title for tool in await client.list_tools()]
    assert len(titles) == len(set(titles))
