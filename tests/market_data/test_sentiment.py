from datetime import date, timedelta

import httpx2
import pytest
from fastmcp import FastMCP

from maverick.market_data import sentiment, tools_sentiment
from maverick.market_data.config import reset_market_data_settings

LAST = date.today() - timedelta(days=2)


def api_body(insufficient: bool = False) -> dict:
    return {
        "data": {
            "as_of": str(LAST),
            "current": {"value": 62, "label": "Bullish"},
            "insufficient_data": insufficient,
            "series": [
                {"day": str(LAST - timedelta(days=6 - i)), "value": 56 + i}
                for i in range(7)
            ],
        }
    }


def transport(status: int, body: dict, seen: list | None = None):
    def handler(request: httpx2.Request) -> httpx2.Response:
        if seen is not None:
            seen.append(request)
        return httpx2.Response(status, json=body)

    return httpx2.MockTransport(handler)


@pytest.fixture(autouse=True)
def fresh_settings():
    reset_market_data_settings()
    yield
    reset_market_data_settings()


async def test_asks_for_seven_days_and_returns_what_arrived() -> None:
    seen: list = []

    result = await sentiment.fetch_crowd_sentiment(
        "btc-usd", "crypto", "test-key", transport(200, api_body(), seen)
    )

    assert dict(seen[0].url.params) == {
        "class": "crypto",
        "identifier": "BTC",
        "days": "7",
    }
    assert seen[0].headers["authorization"] == "Bearer test-key"
    assert result["latest"] == {"value": 62, "label": "Bullish"}
    assert len(result["series"]) == 7
    assert result["as_of"] == str(LAST)


async def test_insufficient_data_has_no_latest_value() -> None:
    result = await sentiment.fetch_crowd_sentiment(
        "AAPL", "stock", "test-key", transport(200, api_body(insufficient=True))
    )

    assert result["latest"] is None


@pytest.mark.parametrize("status", [302, 401, 402, 403, 422, 429, 500])
async def test_errors_do_not_contain_the_key(status: int) -> None:
    with pytest.raises(sentiment.SentimentError) as error:
        await sentiment.fetch_crowd_sentiment(
            "AAPL", "stock", "test-key", transport(status, {"message": "no"})
        )

    assert "test-key" not in str(error.value)


async def test_unexpected_body_is_reported() -> None:
    with pytest.raises(sentiment.SentimentError, match="unexpected"):
        await sentiment.fetch_crowd_sentiment(
            "AAPL", "stock", "test-key", transport(200, {"data": {}})
        )


async def test_tool_is_absent_without_a_key(monkeypatch) -> None:
    monkeypatch.delenv("ASSETFEED_API_KEY", raising=False)
    mcp = FastMCP(name="test")

    tools_sentiment.register(mcp)

    assert await mcp.list_tools() == []


async def test_tool_is_registered_with_a_key(monkeypatch) -> None:
    monkeypatch.setenv("ASSETFEED_API_KEY", "test-key")
    calls = []

    async def fake(ticker, asset_class, api_key):
        calls.append((ticker, asset_class, api_key))
        return {"ticker": ticker}

    monkeypatch.setattr(sentiment, "fetch_crowd_sentiment", fake)
    mcp = FastMCP(name="test")

    tools_sentiment.register(mcp)

    assert [tool.name for tool in await mcp.list_tools()] == [
        "market_data_get_crowd_sentiment"
    ]
    result = await tools_sentiment.get_crowd_sentiment("AAPL")
    assert result == {"status": "success", "ticker": "AAPL"}
    assert calls == [("AAPL", "stock", "test-key")]
