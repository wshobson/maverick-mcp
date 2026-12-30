"""Daily crowd sentiment from the optional AssetFeed API.

Second layer: imports only config and types. The value describes the tone of
public posts. Screening, technical analysis, portfolio and backtesting do not
read it.
"""

from typing import Any, Literal

import httpx2

AssetClass = Literal["stock", "etf", "crypto"]

API_URL = "https://api.assetfeed.com/api/v2/get_market_index"
DAYS = 7
_TIMEOUT_SECONDS = 15.0


class SentimentError(Exception):
    """A lookup that failed, with a message that is safe to show."""


def _message(status: int, symbol: str) -> str:
    if status in (401, 403):
        return "AssetFeed rejected ASSETFEED_API_KEY."
    if status in (402, 429):
        return "AssetFeed request limit reached. Try again later."
    if status == 422:
        return f"AssetFeed does not know {symbol}."
    return f"AssetFeed answered with HTTP {status}."


async def fetch_crowd_sentiment(
    ticker: str,
    asset_class: AssetClass,
    api_key: str,
    transport: httpx2.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Return the latest reading and the daily points AssetFeed has."""
    symbol = ticker.strip().upper()
    if asset_class == "crypto":
        symbol = symbol.removesuffix("-USD")
    if not symbol or len(symbol) > 20:
        raise SentimentError("Give one ticker symbol, for example AAPL.")

    try:
        async with httpx2.AsyncClient(
            timeout=_TIMEOUT_SECONDS, transport=transport
        ) as client:
            response = await client.get(
                API_URL,
                params={"class": asset_class, "identifier": symbol, "days": DAYS},
                headers={"Authorization": f"Bearer {api_key}"},
            )
    except httpx2.HTTPError as error:
        raise SentimentError("AssetFeed could not be reached.") from error

    if response.status_code != 200:
        raise SentimentError(_message(response.status_code, symbol))

    try:
        data = response.json()["data"]
        series = [
            {"day": str(point["day"]), "value": point["value"]}
            for point in data["series"]
            if point["value"] is not None
        ]
        current = data.get("current") or {}
        latest = None
        if not data.get("insufficient_data") and current.get("value") is not None:
            latest = {"value": current["value"], "label": current.get("label")}
        as_of = data.get("as_of")
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise SentimentError("AssetFeed sent an unexpected response.") from error

    return {
        "ticker": symbol,
        "asset_class": asset_class,
        "source": "AssetFeed",
        "as_of": as_of,
        "latest": latest,
        "series": series,
        "note": "Tone of public posts on a 0-100 scale. Not a trading signal.",
    }
