"""Tests for maverick.market_data.tools_company, called through an MCP client."""

import json

import pytest
from fastmcp import Client, FastMCP

from maverick.market_data import tools, tools_company
from maverick.market_data.config import MarketDataSettings
from maverick.market_data.fetchers import MoverFetcher, YFinanceFetcher
from maverick.market_data.service import MarketDataService
from maverick.platform.cache import Cache
from maverick.platform.config import CacheSettings, DatabaseSettings
from maverick.platform.db import create_engine_from_settings
from tests.market_data.test_service_company import (
    INFO,
    NOW,
    StubCompany,
    _chain,
    _earnings,
    _filings,
    _statement,
)

_ARTICLE = {
    "title": "t",
    "source": "s",
    "published": NOW.isoformat(),
    "url": None,
    "summary": None,
}
DATA = {
    "options": _chain(),
    "earnings": _earnings(),
    "news": {"source": "yahoo_ticker_news", "articles": [_ARTICLE] * 25},
    "statement": _statement(),
    "insider_trades": [{"date": "2026-12-22", "insider": "A"}] * 60,
    "filings": _filings(),
    "ratings": {"price_targets": {"mean": 350.3}, "recommendations": []},
}
# {tool: (arguments that change the result, key to read, expected length)}
CALLS = {
    "market_data_get_options_chain": (
        {"expiration": "2027-01-08", "option_type": "calls", "max_strikes": 3},
        "calls",
        3,
    ),
    "market_data_get_earnings": ({"limit": 2}, "past_results", 2),
    "market_data_get_news": ({"limit": 3}, "articles", 3),
    "market_data_get_financial_statements": (
        {
            "statement": "balance",
            "period": "quarterly",
            "limit": 2,
            "all_line_items": True,
        },
        "periods",
        2,
    ),
    "market_data_get_insider_trades": ({"limit": 4}, "trades", 4),
    "market_data_get_sec_filings": ({"limit": 5, "form_type": "8-K"}, "filings", 2),
    "market_data_get_analyst_ratings": ({}, "recommendations", 0),
}


@pytest.fixture
def connect(tmp_path, monkeypatch):
    for module in (tools, tools_company):
        monkeypatch.setattr(module, "_service", None)

    def build(live: bool = False, **data) -> FastMCP:
        info_fn = None if live else lambda symbol: INFO.get(symbol, {})
        yf = YFinanceFetcher(info_fn=info_fn)
        tools.configure(
            MarketDataService(
                create_engine_from_settings(
                    DatabaseSettings(url=f"sqlite:///{tmp_path}/t.db", use_pooling=True)
                ),
                Cache(settings=CacheSettings(sqlite_path=str(tmp_path / "cache.db"))),
                yf,
                MoverFetcher(),
                settings=MarketDataSettings(),
                clock=None if live else lambda: NOW,
                company=None if live else StubCompany(yf, **data),
            )
        )
        mcp = FastMCP("test")
        tools.register(mcp)
        return mcp

    return build


@pytest.mark.parametrize("name", CALLS)
async def test_success_envelope_and_arguments(connect, name):
    arguments, key, length = CALLS[name]
    async with Client(connect(**DATA)) as client:
        result = await client.call_tool(name, {"ticker": "AAPL", **arguments})

    payload = result.data
    json.dumps(payload, allow_nan=False)
    assert payload["status"] == "success", payload
    assert payload["symbol"] == "AAPL"
    assert payload["fetched_at"] == NOW.isoformat()
    assert len(payload[key]) == length


@pytest.mark.parametrize("name", CALLS)
async def test_no_data_is_an_error_envelope(connect, name):
    async with Client(connect()) as client:
        result = await client.call_tool(name, {"ticker": "VOD.L"})

    assert result.data["status"] == "error"
    assert "VOD.L" in result.data["error"]


@pytest.mark.parametrize("name", CALLS)
async def test_unconfigured_service_is_an_error_envelope(monkeypatch, name):
    monkeypatch.setattr(tools_company, "_service", None)
    mcp = FastMCP("test")
    tools.register(mcp)
    async with Client(mcp) as client:
        result = await client.call_tool(name, {"ticker": "AAPL"})

    assert result.data["status"] == "error"
    assert "configure" in result.data["error"]


async def test_annotations_and_parameter_descriptions(connect):
    listed = {tool.name: tool for tool in await connect().list_tools()}

    for name, (arguments, _, _) in CALLS.items():
        tool = listed[name]
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.open_world_hint is True
        properties = tool.parameters["properties"]
        assert set(properties) == {"ticker", *arguments}
        # FastMCP moves each `Args:` entry into the schema.
        for parameter, schema in properties.items():
            assert schema.get("description"), (name, parameter)


@pytest.mark.external
@pytest.mark.parametrize("name", CALLS)
async def test_live_yahoo_still_has_the_shapes_the_fakes_copy(connect, name):
    async with Client(connect(live=True)) as client:
        result = await client.call_tool(name, {"ticker": "AAPL"})

    assert result.data["status"] == "success", result.data
    assert result.data[CALLS[name][1]]
