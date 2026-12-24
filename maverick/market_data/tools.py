"""MCP tool registrations for market data. Top layer: imports service and below."""

import json
from datetime import date
from typing import Any

from fastmcp import FastMCP

from maverick.market_data import tools_company
from maverick.market_data.service import MarketDataService

_READ_ONLY_ANNOTATIONS = {"read_only_hint": True, "open_world_hint": True}
_CHART_LINKS_ANNOTATIONS = {"read_only_hint": True, "open_world_hint": False}
_CLEAR_CACHE_ANNOTATIONS = {
    "read_only_hint": False,
    "open_world_hint": False,
    "destructive_hint": False,
    "idempotent_hint": True,
}

_service: MarketDataService | None = None


def configure(service: MarketDataService) -> None:
    """Wire the module-level service instance every tool function calls through.

    The server assembly phase will replace this globals-based wiring with
    proper dependency injection; this module-level seam keeps the tool
    functions themselves free of any service-construction concerns.
    """
    global _service
    _service = service
    tools_company.configure(service)


def _require_service() -> MarketDataService:
    if _service is None:
        raise RuntimeError("market_data.tools: configure(service) was not called")
    return _service


def _parse_date(value: str | None) -> date | None:
    return date.fromisoformat(value) if value is not None else None


async def _read_price_history(
    service: MarketDataService, ticker: str, start: date | None, end: date | None
) -> dict[str, Any]:
    """One ticker's bars. None at all is an error unless no session is complete."""
    frame = await service.get_price_history(ticker, start, end)
    if frame.empty and await service.has_completed_session(ticker, start, end):
        raise ValueError(
            f"No price history for {ticker} between these dates. The ticker may be "
            "wrong or delisted, or it was not listed yet."
        )
    raw_json = frame.to_json(orient="split", date_format="iso")
    payload: dict[str, Any] = json.loads(raw_json) if raw_json else {}
    payload["ticker"] = ticker
    payload["status"] = "success"
    payload["record_count"] = len(frame)
    return payload


async def get_price_history(
    ticker: str, start_date: str | None = None, end_date: str | None = None
) -> dict[str, Any]:
    """Get daily open, high, low, close, and volume bars for one ticker.

    Returns a table: `columns`, `index` (dates, oldest first), and `data` (one
    row per date), plus `record_count`. Prices are adjusted for splits and
    dividends, so they can differ from what was paid on the day. Today's bar
    keeps changing until the market closes. There is no row limit, and a year
    is about 250 rows.

    For several tickers use market_data_get_price_history_batch, for only the
    latest price market_data_get_quote, and for indicators
    technical_get_full_technical_analysis.

    Bars come from Yahoo through a local cache. They are fetched again when the
    cached copy is over 24 hours old, lacks part of the range, or includes
    today. A ticker that has bars stored by this tool also joins the "local"
    universe of screening_run_screens, and no tool takes it out.

    A ticker without any bars in the range, because it is unknown, delisted, or
    not listed yet, returns an error. A range without a finished trading day
    returns success with `record_count` 0. Crypto, currency pairs, and exchanges
    other than the US, London, Tokyo, Toronto, Australia, Hong Kong, and Xetra
    return an error.

    Args:
        ticker: Stock, ETF, or US index symbol, for example AAPL, BRK.B, VOD.L,
            or ^GSPC.
        start_date: First date to include, as YYYY-MM-DD. Default: 365 days
            before `end_date`.
        end_date: Last date to include, as YYYY-MM-DD. Default: today at the
            ticker's exchange.
    """
    try:
        service = _require_service()
        start = _parse_date(start_date)
        end = _parse_date(end_date)
        return await _read_price_history(service, ticker, start, end)
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def get_price_history_batch(
    tickers: list[str],
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    """Get daily price bars for up to 50 tickers over the same dates.

    `results` holds one entry per ticker: the same table that
    market_data_get_price_history returns (`columns`, `index`, `data`,
    `record_count`), or that ticker's own error. One bad ticker does not stop
    the others. `success_count` and `error_count` add them up. An unknown ticker
    counts as an error.

    Use this to compare tickers, or to load many of them into the "local"
    universe of screening_run_screens. For one ticker use
    market_data_get_price_history, which also describes price adjustment,
    caching, and supported exchanges; all of that is the same here. For the
    latest price only, use market_data_get_quote.

    Every row comes back, so 50 tickers over one year is about 12,500 rows.
    Shorten the date range for a long list. Tickers are fetched one after
    another. More than 50 tickers, or a date that is not valid, fails the whole
    call.

    Args:
        tickers: List of 1 to 50 stock, ETF, or US index symbols, for example
            ["AAPL", "MSFT", "SPY"].
        start_date: First date to include for every ticker, as YYYY-MM-DD.
            Default: 365 days before `end_date`.
        end_date: Last date to include for every ticker, as YYYY-MM-DD.
            Default: today at each ticker's exchange.
    """
    try:
        service = _require_service()
        start = _parse_date(start_date)
        end = _parse_date(end_date)
    except Exception as exc:
        return {"status": "error", "error": str(exc)}

    max_tickers = service.settings.history_batch_max
    if len(tickers) > max_tickers:
        return {
            "status": "error",
            "error": (
                f"Too many tickers: {len(tickers)} exceeds the batch limit "
                f"of {max_tickers}"
            ),
        }

    results: dict[str, Any] = {}
    for ticker in tickers:
        try:
            results[ticker] = await _read_price_history(service, ticker, start, end)
        except Exception as exc:
            results[ticker] = {"status": "error", "error": str(exc)}

    success_count = sum(1 for r in results.values() if r["status"] == "success")
    return {
        "status": "success",
        "results": results,
        "success_count": success_count,
        "error_count": len(results) - success_count,
        "tickers": tickers,
    }


async def get_quote(ticker: str) -> dict[str, Any]:
    """Get the latest price, change on the day, and volume for one ticker.

    Returns `price`, `change` from the previous close, `change_percent` (5.0 is
    5%), `volume` for the day, and `timestamp`, which is when this server
    fetched the quote (UTC) and not when the last trade happened. The price is
    from regular trading hours, without pre-market or after-hours trades. No
    currency is given: the price is in the unit the listing trades in, so VOD.L
    is in pence.

    Use this for "what is it trading at". For daily bars use
    market_data_get_price_history, for ratios and dividends
    market_data_get_stock_fundamentals, and for indexes, sectors, and top movers
    together market_data_get_market_overview.

    Prices come from Yahoo, which can delay them, and are cached for 60 seconds.
    An unknown or delisted ticker returns an error.

    Args:
        ticker: Symbol of a stock, ETF, index, or cryptocurrency, for example
            AAPL, BRK.B, VOD.L, ^GSPC, or BTC-USD.
    """
    try:
        service = _require_service()
        quote = await service.get_quote(ticker)
        payload = quote.model_dump()
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def get_stock_fundamentals(ticker: str) -> dict[str, Any]:
    """Get a company's profile, valuation ratios, margins, and dividend figures.

    Returns these groups: `company` (name, sector, industry, website, business
    description), `market_data` (price, market cap, enterprise value, shares
    outstanding, float), `valuation` (trailing and forward P/E, PEG, price to
    book, price to sales), `financials` (revenue, profit and operating margin,
    ROE, ROA), `trading` (average volume, beta, 52-week high and low), and
    `dividends` (yield, annual rate, payout ratio, ex-dividend date).

    Margins, ROE, and ROA are fractions (0.25 is 25%). Dividend fields ending in
    `_percent` are percents. Revenue covers the last 12 months in the company's
    reporting currency, which can differ from the currency of its market cap.

    For revenue and profit by year or quarter use
    market_data_get_financial_statements, for price targets
    market_data_get_analyst_ratings, and for only the price
    market_data_get_quote.

    Fetched from Yahoo on every call, with no cache. Null means Yahoo has no
    value. ETFs and indexes have few of these fields. A ticker that Yahoo has
    nothing for, for example an unknown one, returns an error.

    Args:
        ticker: Stock symbol, for example AAPL, BRK.B, or VOD.L.
    """
    try:
        service = _require_service()
        fundamentals = await service.get_fundamentals(ticker)
        payload = fundamentals.model_dump()
        groups = [group for name, group in payload.items() if name != "symbol"]
        if all(value is None for group in groups for value in group.values()):
            raise ValueError(
                f"No fundamentals for {ticker}; it may be delisted or not a valid "
                "ticker."
            )
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def get_market_overview() -> dict[str, Any]:
    """Get today's US market picture: indexes, sectors, top movers, and volatility.

    Returns `indices` (S&P 500, Dow Jones, NASDAQ, Russell 2000, VIX, and the
    10-year Treasury yield, each with price and change), `sectors` (change on
    the day in percent for 11 sector ETFs, by sector name), `top_gainers` and
    `top_losers` (up to 10 stocks each), `volatility` (VIX, its change in
    percent, and `fear_level`: "low" under 20, "elevated" under 30, otherwise
    "high"), and `last_updated` in UTC.

    Movers are stocks over $5 that moved more than 5% today, with average volume
    above 1 million shares, from Finviz. If Finviz gives none, they are ranked
    from a fixed list of 15 large US stocks instead, and the response does not
    say so.

    Use this for the market as a whole. For one ticker use market_data_get_quote.
    To find stocks by trend rules use screening_run_screens. The whole result is
    cached for 5 minutes; market_data_clear_market_cache without a ticker clears
    it. Each index and sector change compares the last two closes that Yahoo has.
    One with fewer than two is left out.
    """
    try:
        service = _require_service()
        overview = await service.get_market_overview()
        payload = overview.model_dump()
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def get_chart_links(ticker: str) -> dict[str, Any]:
    """Build links to a ticker's chart pages on four public websites.

    Returns `charts`, with one URL each for TradingView, Finviz, Yahoo Finance,
    and StockCharts. The result is links only, with no image and no price data.

    Use this when a person wants to open an interactive chart in a browser. For
    the numbers behind a chart use market_data_get_price_history. For indicator
    readings use technical_get_full_technical_analysis.

    The links are put together from the ticker text without contacting any site,
    so a ticker that does not exist still returns links. Every site gets the
    same spelling, and they do not all spell class shares and non-US listings
    the same way, so some of those links may not open the right page.

    Args:
        ticker: Stock or ETF symbol in capital letters, for example AAPL. It is
            placed in the links exactly as given.
    """
    try:
        charts = {
            "trading_view": f"https://www.tradingview.com/symbols/{ticker}",
            "finviz": f"https://finviz.com/quote.ashx?t={ticker}",
            "yahoo_finance": f"https://finance.yahoo.com/quote/{ticker}/chart",
            "stock_charts": f"https://stockcharts.com/h-sc/ui?s={ticker}",
        }
        return {"status": "success", "ticker": ticker, "charts": charts}
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def clear_market_cache(ticker: str | None = None) -> dict[str, Any]:
    """Clear cached quotes, so the next request gets a new price from Yahoo.

    With a ticker, this clears its cached quote. Without one, it clears every
    cached quote and the cached market overview. Returns `entries_cleared`,
    which is 0 when nothing was cached.

    This is rarely needed, because quotes expire after 60 seconds and the market
    overview after 5 minutes. Use it only when you need a newer
    market_data_get_quote or market_data_get_market_overview result than that.

    Only temporary copies are removed, and the next request fetches them again.
    Saved price history, screening results, and portfolio data are not touched.
    Cached options, news, earnings, statements, insider trades, filings, and
    analyst ratings are not cleared either. Those expire on their own, after 1
    minute for options, 5 minutes for news, and 6 hours for the rest.

    Args:
        ticker: Symbol whose quote to clear, for example AAPL, spelled as in the
            quote request. Default: every quote and the market overview.
    """
    try:
        service = _require_service()
        entries_cleared = await service.clear_cache(ticker)
        return {
            "status": "success",
            "ticker": ticker,
            "entries_cleared": entries_cleared,
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


_READ_ONLY_TOOLS = (
    (get_price_history, "Get daily price history"),
    (get_price_history_batch, "Get daily price history for many tickers"),
    (get_quote, "Get latest quote"),
    (get_stock_fundamentals, "Get stock fundamentals"),
    (get_market_overview, "Get market overview"),
)


def register(mcp: FastMCP) -> None:
    """Register every market-data tool on `mcp` with honest annotations."""
    for fn, title in _READ_ONLY_TOOLS:
        mcp.tool(
            name=f"market_data_{fn.__name__}",
            title=title,
            annotations=_READ_ONLY_ANNOTATIONS,
        )(fn)
    mcp.tool(
        name=f"market_data_{get_chart_links.__name__}",
        title="Get chart links",
        annotations=_CHART_LINKS_ANNOTATIONS,
    )(get_chart_links)
    mcp.tool(
        name=f"market_data_{clear_market_cache.__name__}",
        title="Clear cached quotes",
        annotations=_CLEAR_CACHE_ANNOTATIONS,
    )(clear_market_cache)
    tools_company.register(mcp)
