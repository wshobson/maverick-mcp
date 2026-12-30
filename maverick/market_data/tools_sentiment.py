"""The optional crowd sentiment tool. Registered only when a key is configured."""

from typing import Any

from fastmcp import FastMCP

from maverick.market_data import sentiment
from maverick.market_data.config import get_market_data_settings

_ANNOTATIONS = {"readOnlyHint": True, "openWorldHint": True}


async def get_crowd_sentiment(
    ticker: str, asset_class: sentiment.AssetClass = "stock"
) -> dict[str, Any]:
    """Get the daily tone of public posts about a stock, ETF, or coin.

    Returns `latest` (0 to 100 with a label from "Very bearish" to "Very
    bullish") and `series`, at most 7 daily points. The newest point can be the
    day before yesterday, so quote `as_of` with the value. `latest` is null when
    there is not enough data.

    Use market_data_get_news for the headlines themselves. This reading
    describes public posts only. It is not a price, a forecast, or a trading
    signal.

    Args:
        ticker: Symbol, for example AAPL, SPY, or BTC.
        asset_class: "stock" (default), "etf", or "crypto".
    """
    try:
        payload = await sentiment.fetch_crowd_sentiment(
            ticker, asset_class, get_market_data_settings().assetfeed_api_key
        )
    except sentiment.SentimentError as error:
        return {"status": "error", "error": str(error)}
    return {"status": "success", **payload}


def register(mcp: FastMCP) -> None:
    """Register the tool on `mcp`, or nothing when ASSETFEED_API_KEY is unset."""
    if not get_market_data_settings().assetfeed_api_key:
        return
    mcp.tool(
        name="market_data_get_crowd_sentiment",
        title="Get crowd sentiment",
        annotations=_ANNOTATIONS,
    )(get_crowd_sentiment)
