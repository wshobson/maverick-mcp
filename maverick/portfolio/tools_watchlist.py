"""Watchlist MCP tools, split out of `tools.py` to stay under the package's
500-line-per-file cap (`tests/structure/test_harness_rules.py`). Same layer
as `tools.py`, which registers them and forwards the service to `configure`
here (`tools_journal.py` is wired the same way).
"""

from typing import Any

from maverick.portfolio.service import PortfolioService

_service: PortfolioService | None = None


def configure(service: PortfolioService | None) -> None:
    global _service
    _service = service


def _require_service() -> PortfolioService:
    if _service is None:
        raise RuntimeError("portfolio.tools: configure(service) was not called")
    return _service


async def portfolio_watchlist_list() -> dict[str, Any]:
    """List saved watchlist IDs, names, and descriptions in creation order."""
    try:
        watchlists = await _require_service().list_watchlists()
        return {
            "status": "success",
            "count": len(watchlists),
            "watchlists": [item.model_dump(mode="json") for item in watchlists],
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_watchlist_create(
    name: str, description: str | None = None
) -> dict[str, Any]:
    """Create a new named watchlist for tracking ticker symbols. The name
    must be unique."""
    try:
        service = _require_service()
        result = await service.create_watchlist(name, description)
        payload = result.model_dump(mode="json")
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_watchlist_add(
    watchlist_id: int, symbol: str, notes: str | None = None
) -> dict[str, Any]:
    """Add a ticker symbol to an existing watchlist. Repeat calls for the
    same symbol add another entry rather than replacing it."""
    try:
        service = _require_service()
        result = await service.add_watchlist_item(watchlist_id, symbol, notes)
        payload = result.model_dump(mode="json")
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_watchlist_remove(watchlist_id: int, symbol: str) -> dict[str, Any]:
    """Remove a ticker symbol from a watchlist."""
    try:
        service = _require_service()
        result = await service.remove_watchlist_item(watchlist_id, symbol)
        payload = result.model_dump(mode="json")
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_watchlist_brief(watchlist_id: int) -> dict[str, Any]:
    """Intelligence brief for every symbol on a watchlist: notes, days on
    watchlist, and the current price via market_data."""
    try:
        service = _require_service()
        result = await service.watchlist_brief(watchlist_id)
        payload = result.model_dump(mode="json")
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}
