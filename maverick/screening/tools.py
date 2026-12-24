"""MCP tool registrations for screening. Top layer: imports service and below."""

from typing import Any, cast

from fastmcp import FastMCP

from maverick.screening.service import ScreeningService
from maverick.screening.types import (
    ScreeningCriteria,
    ScreeningResult,
    ScreenName,
    UniverseName,
)

_READ_ONLY_ANNOTATIONS = {"read_only_hint": True}
_RUN_SCREENS_ANNOTATIONS = {
    "read_only_hint": False,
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
    "Yahoo's stock screener returned no symbols and none are loaded locally, "
    "so there is nothing to screen. Try again later, or " + _ADD_SYMBOLS_HINT
)
# A run in which no symbol qualifies stores no rows either, so the message
# covers both cases.
_NO_SNAPSHOT_MESSAGE = (
    "No screening results are stored. Run screening_run_screens to compute "
    "them. If you already ran it, no symbol qualified."
)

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


async def _results_payload(
    service: ScreeningService, results: list[ScreeningResult], screen: ScreenName
) -> dict[str, Any]:
    """The result list, plus what to do when nothing is stored for `screen`."""
    payload: dict[str, Any] = {
        "status": "success",
        "results": [result.model_dump() for result in results],
        "count": len(results),
    }
    if not results and not await service.has_snapshot(screen):
        payload["message"] = _NO_SNAPSHOT_MESSAGE
    return payload


async def screening_get_bullish(
    limit: int = 20, min_score: int | None = None
) -> dict[str, Any]:
    """Top bullish-momentum screen results, newest snapshot only."""
    try:
        service = _require_service()
        results = await service.get_bullish(limit, min_score)
        return await _results_payload(service, results, "bullish")
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def screening_get_bearish(
    limit: int = 20, min_score: int | None = None
) -> dict[str, Any]:
    """Top bearish screen results, newest snapshot only."""
    try:
        service = _require_service()
        results = await service.get_bearish(limit, min_score)
        return await _results_payload(service, results, "bearish")
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def screening_get_supply_demand(
    limit: int = 20, min_momentum_score: float | None = None
) -> dict[str, Any]:
    """Top supply/demand breakout screen results, newest snapshot only."""
    try:
        service = _require_service()
        results = await service.get_supply_demand(limit, min_momentum_score)
        return await _results_payload(service, results, "supply_demand")
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def screening_get_all() -> dict[str, Any]:
    """Latest snapshot across all three screens (each independently dated)."""
    try:
        service = _require_service()
        all_results = await service.get_all()
        payload = all_results.model_dump()
        payload["status"] = "success"
        # No filter applies here, so three empty lists mean nothing is stored.
        if not (
            all_results.bullish or all_results.bearish or all_results.supply_demand
        ):
            payload["message"] = _NO_SNAPSHOT_MESSAGE
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def screening_get_by_criteria(
    min_momentum_score: float | None = None,
    min_volume: int | None = None,
    max_price: float | None = None,
    min_combined_score: int | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Latest bullish screen results filtered by arbitrary criteria (AND-ed)."""
    try:
        service = _require_service()
        criteria = ScreeningCriteria(
            min_momentum_score=min_momentum_score,
            min_volume=min_volume,
            max_price=max_price,
            min_combined_score=min_combined_score,
        )
        results = await service.get_by_criteria(criteria, limit)
        return await _results_payload(service, results, "bullish")
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def screening_run_screens(
    screen: str | None = None, universe: str = "combined"
) -> dict[str, Any]:
    """Recompute one screen (or all three when `screen` is omitted) and persist it.

    `universe` picks the symbols to screen:
    - "combined" (default): the symbols you have loaded, then the largest US
      stocks from Yahoo's screener, up to SCR_UNIVERSE_MAX (200) in total.
      Works on a fresh install and needs no API key. If Yahoo's screener
      fails, it screens your loaded symbols only and says so.
    - "local": only the symbols you have loaded with a price-history fetch.

    Always returns a `screen name -> ScreenRun` mapping under `results`, even
    for a single explicit screen, so callers never need to branch on shape.
    `universe` in the result says which universe was used and how many
    symbols came from each source. With no symbols to screen, returns an
    error that says how to get some.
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
    screening_get_bullish,
    screening_get_bearish,
    screening_get_supply_demand,
    screening_get_all,
    screening_get_by_criteria,
)


def register(mcp: FastMCP) -> None:
    """Register all six screening tools on `mcp` with honest annotations."""
    for fn in _READ_ONLY_TOOLS:
        mcp.tool(name=fn.__name__, annotations=_READ_ONLY_ANNOTATIONS)(fn)
    mcp.tool(
        name=screening_run_screens.__name__,
        annotations=_RUN_SCREENS_ANNOTATIONS,
    )(screening_run_screens)
