"""MCP tool registrations for technical. Top layer: imports service and below."""

from typing import Any

from fastmcp import FastMCP

from maverick.technical.service import TechnicalService

_READ_ONLY_ANNOTATIONS = {"read_only_hint": True, "open_world_hint": True}

_service: TechnicalService | None = None


def configure(service: TechnicalService) -> None:
    """Wire the module-level service instance every tool function calls through.

    The server assembly phase will replace this globals-based wiring with
    proper dependency injection; this module-level seam keeps the tool
    functions themselves free of any service-construction concerns.
    """
    global _service
    _service = service


def _require_service() -> TechnicalService:
    if _service is None:
        raise RuntimeError("technical.tools: configure(service) was not called")
    return _service


async def technical_get_rsi_analysis(
    ticker: str, period: int | None = None, days: int | None = None
) -> dict[str, Any]:
    """Get the latest RSI (relative strength index) reading for one ticker.

    Returns `current` (0 to 100), `period`, `signal`, and a one-sentence
    `description`. `signal` is "overbought" above 70 and "oversold" below 30.
    Between those it is "bullish" above 50 and "bearish" at 50 or below. This is
    a single reading, not a series.

    Use this when you need only RSI, or a period other than 14 days. For a
    general look at a stock call technical_get_full_technical_analysis once; it
    includes the same 14-day RSI and the date of the newest bar.

    RSI is calculated here from daily closes adjusted for splits and dividends,
    with Wilder's smoothing. While the market is open the newest bar is
    unfinished, so the reading can still change. Prices come from Yahoo through
    the same cache as market_data_get_price_history, so the ticker also joins
    the "local" screening universe. An unknown ticker, or one with fewer bars
    than `period`, returns an error.

    Args:
        ticker: Stock, ETF, or US index symbol, such as AAPL, BRK.B, or ^GSPC.
        period: Number of daily bars in the calculation, 2 or more. Default 14.
            A shorter period reacts faster to price changes.
        days: Calendar days of price history to load. Default 400, and lower
            values are raised to 400. Raise it only for a `period` above about
            250.
    """
    try:
        service = _require_service()
        result = await service.get_rsi(ticker, days=days, period=period)
        payload = result.model_dump()
        payload["ticker"] = ticker.upper()
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def technical_get_macd_analysis(
    ticker: str,
    fast_period: int | None = None,
    slow_period: int | None = None,
    signal_period: int | None = None,
    days: int | None = None,
) -> dict[str, Any]:
    """Get the latest MACD values and any new crossover for one ticker.

    Returns `macd` (fast average minus slow average), `signal_line` (an average
    of `macd`), and `histogram` (`macd` minus `signal_line`), in the ticker's
    price units, so they are not comparable between stocks. `indicator_signal`
    is "bullish" when `macd` is above the signal line, "bearish" below it, and
    "neutral" when equal. `crossover` says whether `macd` crossed the signal
    line on the newest daily bar; an earlier cross reads "no recent crossover".

    Use this when you need only MACD, or other periods than 12, 26, and 9. For a
    general look at a stock call technical_get_full_technical_analysis once,
    which includes the default MACD.

    Averages are exponential, on daily closes adjusted for splits and dividends.
    The newest bar is unfinished while the market is open. Prices come from
    Yahoo through the same cache as market_data_get_price_history, so the ticker
    also joins the "local" screening universe. An unknown ticker, or one with
    too few bars, returns an error.

    Args:
        ticker: Stock, ETF, or US index symbol, such as AAPL, BRK.B, or ^GSPC.
        fast_period: Daily bars in the fast average. Default 12. If it is larger
            than `slow_period`, the two are swapped.
        slow_period: Daily bars in the slow average. Default 26.
        signal_period: Daily bars in the signal line's average. Default 9.
        days: Calendar days of price history to load. Default 400, and lower
            values are raised to 400. Raise it only for very long periods.
    """
    try:
        service = _require_service()
        result = await service.get_macd(
            ticker,
            days=days,
            fast_period=fast_period,
            slow_period=slow_period,
            signal_period=signal_period,
        )
        payload = result.model_dump()
        payload["ticker"] = ticker.upper()
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def technical_get_support_resistance(
    ticker: str, days: int | None = None
) -> dict[str, Any]:
    """Get the lowest low and highest high of a recent window as support and resistance.

    Returns `support` and `resistance`, each a list with one price: the lowest
    low and the highest high in the window. `bars_analyzed` is the number of
    trading days used, and `method` is always "observed_range". This is the
    plain price range. It does not look for pivots or several levels, and it
    does not predict anything.

    Use this when you need only these levels, or for a stock with under 200 days
    of history, which technical_get_full_technical_analysis rejects. That tool
    returns the same levels together with trend and momentum indicators, so do
    not call both.

    Prices are in the ticker's own currency, adjusted for splits and dividends,
    and today's unfinished bar counts. They come from Yahoo through the same
    cache as market_data_get_price_history, so the ticker also joins the "local"
    screening universe. An unknown ticker, or a window without a trading day,
    returns an error.

    Args:
        ticker: Stock, ETF, or US index symbol, such as AAPL, BRK.B, or ^GSPC.
        days: Length of the window in calendar days up to today, 1 or more, for
            example 90 or 365. Default: the last 30 trading days, which is about
            six weeks.
    """
    try:
        service = _require_service()
        result = await service.get_support_resistance(ticker, days=days)
        payload = result.model_dump()
        payload["ticker"] = ticker.upper()
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def technical_get_full_technical_analysis(
    ticker: str, days: int | None = None
) -> dict[str, Any]:
    """Analyze one ticker's trend, momentum, volatility, and volume in one call.

    Returns `current_price` (newest daily close), `outlook` ("strongly bullish"
    to "strongly bearish"), `trend` (score, direction, ADX), `rsi` (14 days),
    `macd` (12, 26, 9), `stochastic` (14, 3, 3), `bollinger` (20 days, 2
    standard deviations), `volume` against its 10-day average, and `levels`
    (support and resistance). `analysis_metadata.as_of` is the date of the
    newest bar, which is unfinished while the market is open.

    `trend.score` counts how many of 7 checks pass, such as the close above its
    50-day average. 5 or more is bullish and 2 or fewer bearish. `outlook`
    combines trend, RSI, MACD, and stochastic by fixed rules. It sums up past
    prices and does not forecast.

    Start here for a general look at a stock. Use technical_get_rsi_analysis or
    technical_get_macd_analysis only for other periods or a single reading, and
    technical_get_support_resistance for levels alone.

    Needs 200 daily bars, so a recent listing returns an error; the other
    technical tools can still work for it. Prices come from Yahoo through the
    same cache as market_data_get_price_history, so the ticker also joins the
    "local" screening universe.

    Args:
        ticker: Stock, ETF, or US index symbol, such as AAPL, BRK.B, or ^GSPC.
        days: Window for `levels` in calendar days, 1 or more. Default: the last
            30 trading days. The indicators always use at least 400 calendar
            days of history, whatever this is.
    """
    try:
        service = _require_service()
        result = await service.get_full_analysis(ticker, days=days)
        payload = result.model_dump()
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


_TOOLS = (
    (technical_get_rsi_analysis, "Get RSI analysis"),
    (technical_get_macd_analysis, "Get MACD analysis"),
    (technical_get_support_resistance, "Get support and resistance"),
    (technical_get_full_technical_analysis, "Get full technical analysis"),
)


def register(mcp: FastMCP) -> None:
    """Register all four technical tools on `mcp`, all honestly read-only."""
    for fn, title in _TOOLS:
        mcp.tool(name=fn.__name__, title=title, annotations=_READ_ONLY_ANNOTATIONS)(fn)
