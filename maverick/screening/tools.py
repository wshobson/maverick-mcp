"""MCP tool registrations for screening. Top layer: imports service and below."""

from typing import Annotated, Any, cast

from fastmcp import FastMCP
from pydantic import Field

from maverick.screening.service import ScreeningService
from maverick.screening.types import (
    ScreeningCriteria,
    ScreeningResult,
    ScreenName,
    UniverseName,
)

_READ_ONLY_ANNOTATIONS = {"read_only_hint": True, "open_world_hint": False}
_RUN_SCREENS_ANNOTATIONS = {
    "read_only_hint": False,
    "open_world_hint": True,
    "destructive_hint": False,
    "idempotent_hint": True,
}

_ADD_SYMBOLS_HINT = (
    "fetch price history for the tickers you want to screen with "
    "market_data_get_price_history or market_data_get_price_history_batch, "
    "then run the screens again."
)
# `local` is only the symbols the user loaded, so a fresh install has none.
_NO_LOCAL_SYMBOLS_ERROR = (
    "No symbols are loaded locally yet, so there is nothing to screen. Run "
    'again with universe="combined" to screen the largest US stocks, or '
    + _ADD_SYMBOLS_HINT
)
# `combined` is empty only when Yahoo's screener gave nothing and the user
# has loaded nothing either.
_NO_SYMBOLS_ERROR = (
    "Yahoo's stock screener failed or returned no symbols, and none are loaded "
    "locally, so there is nothing to screen. Try again later, or " + _ADD_SYMBOLS_HINT
)
_SCREENS: tuple[ScreenName, ...] = ("bullish", "bearish", "supply_demand")

# The schema lists these values, but the service is what checks them, so that a
# wrong one returns the usual error payload.
_Screen = Annotated[
    str, Field(json_schema_extra={"enum": ["bullish", "bearish", "supply_demand"]})
]
_Universe = Annotated[str, Field(json_schema_extra={"enum": ["combined", "local"]})]

_service: ScreeningService | None = None


def configure(service: ScreeningService) -> None:
    """Wire the module-level service instance every tool function calls through.

    The server assembly phase will replace this globals-based wiring with
    proper dependency injection; this module-level seam keeps the tool
    functions themselves free of any service-construction concerns.
    """
    global _service
    _service = service


def _require_service() -> ScreeningService:
    if _service is None:
        raise RuntimeError("screening.tools: configure(service) was not called")
    return _service


async def _why_empty(service: ScreeningService, screens: list[ScreenName]) -> str:
    """Say which of `screens` never ran and which ran without a match.

    Empty text when each one has stored results, so only a filter left none.
    """
    parts: list[str] = []
    never_ran = False
    for screen in screens:
        last_run = await service.get_last_run(screen)
        if last_run is None:
            never_ran = True
            parts.append(f"No run of the {screen} screen is recorded.")
        elif last_run.symbols_qualified == 0:
            parts.append(
                f"The {screen} screen ran on {last_run.date_analyzed} and no "
                "symbol qualified."
            )
    if never_ran:
        parts.append("Call screening_run_screens to calculate results.")
    return " ".join(parts)


async def _results_payload(
    service: ScreeningService, results: list[ScreeningResult], screen: ScreenName
) -> dict[str, Any]:
    """The result list, plus a `message` when the newest run has none at all."""
    payload: dict[str, Any] = {
        "status": "success",
        "results": [result.model_dump() for result in results],
        "count": len(results),
    }
    if not results and (message := await _why_empty(service, [screen])):
        payload["message"] = message
    return payload


async def screening_get_bullish(
    limit: int = 20, min_score: int | None = None
) -> dict[str, Any]:
    """List the stocks that passed the bullish trend screen, highest score first.

    `combined_score` runs from 50 (needed to qualify) to 120: 25 points each for a
    close above the 50, 150, and 200-day average, 25 when those averages are in that
    order from high to low, 10 for volume over 1.5 times its 30-day average, and 10
    for a 14-day RSI under 80. `momentum_score` (0 to 100) is 5 points for each
    percent the close is above the 200-day average. It is null in results from older
    server versions.

    Each result also has the symbol, close, `indicators` (the values used), `flags`
    (which rules passed), and `reason`.

    Reads what the newest screening_run_screens saved, without using the network.
    Run that again when its day, `date_analyzed`, is too old. An empty list has a
    `message` if the screen never ran or no stock qualified.

    For a price, volume, or momentum filter use screening_get_by_criteria. For a
    stricter uptrend use screening_get_supply_demand, and for weak stocks
    screening_get_bearish.

    Args:
        limit: Most results to return, 1 to 100. Default 20. Below 1 is an
            error, and more than 100 counts as 100.
        min_score: Lowest `combined_score` to include, for example 100. Default:
            every stock that qualified.
    """
    try:
        service = _require_service()
        results = await service.get_bullish(limit, min_score)
        return await _results_payload(service, results, "bullish")
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def screening_get_bearish(
    limit: int = 20, min_score: int | None = None
) -> dict[str, Any]:
    """List the stocks that passed the bearish weakness screen, weakest first.

    `combined_score` runs from 40 (needed to qualify) to 100, and higher means
    weaker: 20 points each for a close below the 50-day average, a close below the
    200-day average, and a fall on volume over 1.2 times its 30-day average; 15 for
    a 14-day RSI under 30, or 10 for one under 40; 15 for MACD below its signal
    line; and 10 when the daily range (ATR) is under 0.8 times its 20-day average.

    Each result also has the symbol, close, `indicators` (the values used), `flags`
    (which rules passed), and `reason`. `momentum_score` is always null here.

    Reads what the newest screening_run_screens saved, without using the network.
    Run that again when its day, `date_analyzed`, is too old. An empty list has a
    `message` if the screen never ran or no stock qualified.

    For a price or volume filter use screening_get_by_criteria. For strong stocks
    use screening_get_bullish or screening_get_supply_demand.

    Args:
        limit: Most results to return, 1 to 100. Default 20. Below 1 is an
            error, and more than 100 counts as 100.
        min_score: Lowest `combined_score` to include, for example 60. Default:
            every stock that qualified.
    """
    try:
        service = _require_service()
        results = await service.get_bearish(limit, min_score)
        return await _results_payload(service, results, "bearish")
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def screening_get_supply_demand(
    limit: int = 20, min_momentum_score: float | None = None
) -> dict[str, Any]:
    """List the stocks that passed the strict uptrend (supply and demand) screen.

    A stock qualifies only if its close is above its 50, 150, and 200-day averages,
    those averages are in that order from high to low, and the 200-day average has
    risen over the last month. It does not look for supply or demand price zones.
    For looser rules use screening_get_bullish, and for a price or volume filter
    screening_get_by_criteria.

    `combined_score` is 50, plus 25 for volume over 1.2 times its 30-day average,
    plus 25 for a close within 25% of its 252-day high. The highest comes first,
    with ties in no set order. `momentum_score` (0 to 100) is 5 points for each
    percent the close is above the 200-day average. Each result also has the
    symbol, close, `indicators`, `flags`, and `reason`.

    Reads what the newest screening_run_screens saved, without using the network.
    Run that again when its day, `date_analyzed`, is too old. An empty list has a
    `message` if the screen never ran or no stock qualified.

    Args:
        limit: Most results to return, 1 to 100. Default 20. Below 1 is an
            error, and more than 100 counts as 100.
        min_momentum_score: Lowest `momentum_score` to include, 0 to 100. For
            example, 50 means at least 10% above the 200-day average. Default:
            every stock that qualified.
    """
    try:
        service = _require_service()
        results = await service.get_supply_demand(limit, min_momentum_score)
        return await _results_payload(service, results, "supply_demand")
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def screening_get_all() -> dict[str, Any]:
    """Get every saved result of the bullish, bearish, and supply and demand screens.

    Returns three lists, `bullish`, `bearish`, and `supply_demand`, each with the
    highest score first. Each result has the symbol, close, `combined_score`,
    `indicators`, `flags`, and `reason`. The tool for each screen explains its
    scoring rules.

    Use this to compare the screens or see which stocks are in more than one.
    There is no limit or filter, so it can return hundreds of results. For the
    top of one list use screening_get_bullish, screening_get_bearish, or
    screening_get_supply_demand, which take a limit.

    Reads saved results, without using the network. Each list is from the newest
    screening_run_screens of its own screen, so the three can be from different
    days. Check `date_analyzed` on the results; the one at the top level is always
    null. When a list is empty, `message` says whether that screen never ran, or
    ran on a given day without a match.
    """
    try:
        service = _require_service()
        all_results = await service.get_all()
        payload = all_results.model_dump()
        payload["status"] = "success"
        empty = [screen for screen in _SCREENS if not payload[screen]]
        if message := await _why_empty(service, empty):
            payload["message"] = message
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def screening_get_by_criteria(
    min_momentum_score: float | None = None,
    min_volume: int | None = None,
    max_price: float | None = None,
    min_combined_score: int | None = None,
    limit: int = 20,
    screen: _Screen = "bullish",
) -> dict[str, Any]:
    """Filter one screen's saved results by maximum price, minimum volume, or score.

    Use this for a question with conditions, such as bearish stocks under $50 that
    trade over 1 million shares. A stock must meet every filter you set. To see only
    the top results of one screen, use screening_get_bullish, screening_get_bearish,
    or screening_get_supply_demand, which also explain that screen's scores.

    Each result has `symbol`, `close`, `combined_score`, `momentum_score`,
    `indicators` (with `volume`), `flags`, and `reason`.

    Searches only stocks that passed the chosen screen, not the whole market, and
    lists the highest score first.

    Reads what the newest screening_run_screens saved, without using the network.
    Prices and volumes are the newest that run had, and `date_analyzed` is its day.
    If the list is empty, `message` says whether the screen never ran or found no
    stock at all. Without a `message`, no stock met your filters.

    Args:
        min_momentum_score: Lowest `momentum_score` to include, 0 to 100. For
            example, 50 means at least 10% above the 200-day average. Results
            with a null score never match. An error with "bearish", whose
            results have no such score. Default: no filter.
        min_volume: Fewest shares traded on the last day of data, for example
            1000000. Default: no filter.
        max_price: Highest closing price to include, in the stock's own
            currency. Default: no filter.
        min_combined_score: Lowest `combined_score` to include. Scores run from
            50 to 120 for bullish, 40 to 100 for bearish, where higher means
            weaker, and 50 to 100 for supply_demand. Default: no filter.
        limit: Most results to return, 1 to 100. Default 20. Below 1 is an
            error, and more than 100 counts as 100.
        screen: Whose results to filter: "bullish" (default), "bearish", or
            "supply_demand".
    """
    try:
        service = _require_service()
        criteria = ScreeningCriteria(
            min_momentum_score=min_momentum_score,
            min_volume=min_volume,
            max_price=max_price,
            min_combined_score=min_combined_score,
        )
        # The service rejects an unknown screen, as in screening_run_screens.
        chosen = cast(ScreenName, screen)
        results = await service.get_by_criteria(criteria, limit, chosen)
        return await _results_payload(service, results, chosen)
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def screening_run_screens(
    screen: _Screen | None = None, universe: _Universe = "combined"
) -> dict[str, Any]:
    """Run the bullish, bearish, or supply and demand screens now and save the results.

    This is the only screening tool that calculates. The screening_get_* tools read
    what it saves, so call it before them on first use or when their
    `date_analyzed` is old. It returns counts, not stocks: the symbols screened,
    qualified, and failed for each screen, and in `universe` where they came from.

    It loads 400 calendar days of prices from Yahoo for up to 200 symbols, so it is
    slow. No API key is needed. For one stock use
    technical_get_full_technical_analysis instead.

    Each screen keeps one set of results per day, and earlier days are kept. A
    second run on the same day writes that day's set again from the symbols it
    covers, so symbols it leaves out are no longer in it. If no prices can be
    loaded, the saved results stay. Symbols with under 200 days of prices (221 for
    supply_demand) never qualify. With no symbols to screen, it returns an error
    that says how to add some.

    Args:
        screen: "bullish", "bearish", or "supply_demand". Default: all three,
            which loads the prices only once.
        universe: Which symbols to screen. "combined" (default) is the tickers
            you have loaded, then the largest US stocks from Yahoo's screener,
            up to 200 in total. If no large stock can be added, for example
            because that screener fails, only your tickers are used and
            `universe.note` says why. "local" is only tickers you have loaded,
            for example with market_data_get_price_history. If you have loaded
            more than 200, the note says how many were left out.
    """
    try:
        service = _require_service()
        # The service validates `screen` and `universe` at runtime (raising
        # ValueError for an unknown value, caught below as an honest error
        # payload); these casts only satisfy the type checker for values
        # whose validity isn't known until then.
        chosen = cast(UniverseName, universe)
        if screen is None:
            runs = await service.run_all_screens(chosen)
        else:
            runs = {screen: await service.run_screen(cast(ScreenName, screen), chosen)}
        if all(run.symbols_screened == 0 for run in runs.values()):
            error = (
                _NO_LOCAL_SYMBOLS_ERROR if universe == "local" else _NO_SYMBOLS_ERROR
            )
            return {"status": "error", "error": error}
        # One sweep screens one universe, so every run carries the same one.
        used = next(iter(runs.values())).universe
        return {
            "status": "success",
            "universe": used.model_dump(),
            "results": {
                name: run.model_dump(exclude={"universe"}) for name, run in runs.items()
            },
            "count": len(runs),
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


_READ_ONLY_TOOLS = (
    (screening_get_bullish, "Get bullish screen results"),
    (screening_get_bearish, "Get bearish screen results"),
    (screening_get_supply_demand, "Get supply and demand screen results"),
    (screening_get_all, "Get results of all screens"),
    (screening_get_by_criteria, "Filter screen results"),
)


def register(mcp: FastMCP) -> None:
    """Register all six screening tools on `mcp` with honest annotations."""
    for fn, title in _READ_ONLY_TOOLS:
        mcp.tool(name=fn.__name__, title=title, annotations=_READ_ONLY_ANNOTATIONS)(fn)
    mcp.tool(
        name=screening_run_screens.__name__,
        title="Run stock screens",
        annotations=_RUN_SCREENS_ANNOTATIONS,
    )(screening_run_screens)
