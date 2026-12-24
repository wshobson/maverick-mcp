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
    """List the saved watchlists and their IDs, oldest first.

    Call this first to find the `watchlist_id` that portfolio_watchlist_add,
    portfolio_watchlist_remove, and portfolio_watchlist_brief need. It does not show
    the symbols on each list: use portfolio_watchlist_brief for those.

    Returns `count` and `watchlists`, each with `id`, `name`, and `description`. When
    there are none the list is empty; portfolio_watchlist_create makes one. Reads only
    the local database. Watchlists are shared by the whole server and do not belong to
    a `user_id` or a portfolio.
    """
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
    """Create an empty, named watchlist for symbols the user wants to follow.

    Call portfolio_watchlist_list first, since an existing list may do. A watchlist
    holds symbols and notes only: to record shares the user owns, use
    portfolio_add_position.

    Returns the new watchlist's `id`, `name`, and `description`. Pass the `id` to
    portfolio_watchlist_add to put symbols on it. A name already in use returns an
    error and creates nothing. No tool can rename a watchlist, so confirm the name
    first. To delete one use portfolio_watchlist_delete. It is saved in the local
    database.

    Args:
        name: Name of the watchlist. Must be unique and not blank. Upper and lower
            case count as different, so "Tech" and "tech" are two lists.
        description: What the list is for. Default: none. It cannot be changed later.
    """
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
    """Add one symbol to an existing watchlist, with an optional note.

    Every call adds a new entry, even if the symbol is already on the list. Check with
    portfolio_watchlist_brief first to avoid duplicates. An entry cannot be edited: to
    change a note, use portfolio_watchlist_remove and add the symbol again, which
    restarts its day count.

    This only follows a symbol. To record shares the user owns use
    portfolio_add_position.

    Returns the entry's `id`, `watchlist_id`, `symbol`, `added_at` (UTC), and `notes`.
    An unknown `watchlist_id` or a blank symbol returns an error. Nothing checks that
    the symbol exists, so a mistyped one is saved and later shows no price. Writes
    only to the local database.

    Args:
        watchlist_id: ID of the watchlist, from portfolio_watchlist_list or
            portfolio_watchlist_create.
        symbol: One stock or ETF symbol, for example AAPL or BRK.B. Saved in upper
            case, without spaces around it.
        notes: Why the symbol is worth following. Default: none.
    """
    try:
        service = _require_service()
        result = await service.add_watchlist_item(watchlist_id, symbol, notes)
        payload = result.model_dump(mode="json")
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_watchlist_remove(watchlist_id: int, symbol: str) -> dict[str, Any]:
    """Remove a symbol from one watchlist, with every duplicate entry for it.

    All of the symbol's entries on that list are deleted with their notes and added
    dates, and cannot be restored. Other watchlists and portfolio holdings are not
    changed. To delete the whole watchlist use portfolio_watchlist_delete. To remove
    shares from a portfolio use portfolio_remove_position.

    Returns `watchlist_id`, `symbol`, and `removed`. `removed` is false when the
    symbol was not on the list, which is not an error. An unknown `watchlist_id`
    returns an error. Changes only the local database.

    Args:
        watchlist_id: ID of the watchlist, from portfolio_watchlist_list.
        symbol: Symbol to remove, spelled as portfolio_watchlist_brief shows it. Upper
            or lower case both work, and spaces around it are ignored.
    """
    try:
        service = _require_service()
        result = await service.remove_watchlist_item(watchlist_id, symbol)
        payload = result.model_dump(mode="json")
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_watchlist_delete(watchlist_id: int) -> dict[str, Any]:
    """Delete one watchlist and every symbol on it.

    Use this when the user no longer wants the list. To take one symbol off a list use
    portfolio_watchlist_remove. There is no undo, and the notes on its symbols are
    lost: show the user the list with portfolio_watchlist_brief, and delete it only
    after they agree.

    Returns `watchlist_id`, `name`, and `symbols_removed`, the number of entries
    deleted, where a symbol added twice counts twice. An unknown ID returns an error
    and deletes nothing. A new watchlist can get the ID of a deleted one, so look the
    ID up again before using it.

    Other watchlists, portfolio holdings, and the trade journal are not changed.
    Changes only the local database.

    Args:
        watchlist_id: ID of the watchlist to delete, from portfolio_watchlist_list.
    """
    try:
        service = _require_service()
        result = await service.delete_watchlist(watchlist_id)
        payload = result.model_dump(mode="json")
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_watchlist_brief(watchlist_id: int) -> dict[str, Any]:
    """Show the symbols on one watchlist with their current prices and notes.

    Use this to see what is on a list; portfolio_watchlist_list returns each list's
    ID, name, and description, but not its symbols. It gives a price, not an analysis.
    For the day's change and volume use market_data_get_quote. To rank several symbols
    use portfolio_compare_tickers. For shares the user owns use
    portfolio_get_my_portfolio.

    Returns `count` and `items`, in the order they were added, each with `symbol`,
    `current_price`, `notes`, and `days_on_watchlist` (full days since it was added).
    A symbol added twice appears twice.

    Prices come from Yahoo Finance, can be delayed, and are cached for about a minute.
    A price that cannot be fetched is null. An empty watchlist returns no items, and
    an unknown ID returns an error.

    Args:
        watchlist_id: ID of the watchlist, from portfolio_watchlist_list.
    """
    try:
        service = _require_service()
        result = await service.watchlist_brief(watchlist_id)
        payload = result.model_dump(mode="json")
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}
