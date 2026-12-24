"""MCP tool registrations for portfolio. Top layer: imports service and below."""

import json
from decimal import Decimal
from typing import Any

from fastmcp import FastMCP

from maverick.portfolio import (
    tools_import,
    tools_journal,
    tools_risk,
    tools_watchlist,
)
from maverick.portfolio.service import PortfolioService
from maverick.portfolio.service_journal import JournalService
from maverick.portfolio.tools_import import portfolio_import_positions
from maverick.portfolio.tools_journal import (
    portfolio_get_strategy_performance,
    portfolio_journal_add_trade,
    portfolio_journal_close_trade,
    portfolio_journal_delete_trade,
    portfolio_journal_list_trades,
    portfolio_journal_review,
    portfolio_journal_update_trade,
)
from maverick.portfolio.tools_risk import (
    portfolio_check_position_risk,
    portfolio_compare_tickers,
    portfolio_correlation_analysis,
    portfolio_get_regime_adjusted_sizing,
    portfolio_get_risk_alerts,
    portfolio_get_risk_dashboard,
    portfolio_risk_adjusted_analysis,
)
from maverick.portfolio.tools_watchlist import (
    portfolio_watchlist_add,
    portfolio_watchlist_brief,
    portfolio_watchlist_create,
    portfolio_watchlist_delete,
    portfolio_watchlist_list,
    portfolio_watchlist_remove,
)

# `open_world_hint` is True for tools that can call Yahoo Finance, and False for
# tools that only touch the local database.
_ONLINE_READ_ANNOTATIONS = {"read_only_hint": True, "open_world_hint": True}
_LOCAL_READ_ANNOTATIONS = {"read_only_hint": True, "open_world_hint": False}
_LOCAL_ADD_ANNOTATIONS = {
    "read_only_hint": False,
    "destructive_hint": False,
    "idempotent_hint": False,
    "open_world_hint": False,
}
# Adding a position looks up its sector.
_ADD_POSITION_ANNOTATIONS = {**_LOCAL_ADD_ANNOTATIONS, "open_world_hint": True}
# Idempotent, unlike the adds: an import skips tickers already held.
_IMPORT_ANNOTATIONS = {**_ADD_POSITION_ANNOTATIONS, "idempotent_hint": True}
_REMOVE_ANNOTATIONS = {
    "read_only_hint": False,
    "destructive_hint": True,
    "idempotent_hint": False,
    "open_world_hint": False,
}
# A second identical call changes nothing more: the rows are gone, or already
# have the new values. Unlike partial-shares `portfolio_remove_position`.
_REPEATABLE_ANNOTATIONS = {**_REMOVE_ANNOTATIONS, "idempotent_hint": True}

_service: PortfolioService | None = None


def configure(
    service: PortfolioService, journal_service: JournalService | None = None
) -> None:
    """Wire the module-level service instances every tool function calls
    through. `journal_service` is forwarded to `tools_journal.configure`:
    `JournalService` is a standalone domain service (see
    `service_journal.py`'s module docstring for why it isn't composed
    inside `PortfolioService`), so its tool functions live in, and are
    configured by, that sibling module -- optional here so every
    pre-existing `configure(service)` call site keeps working unchanged.

    The server assembly phase will replace this globals-based wiring with
    proper dependency injection; this module-level seam keeps the tool
    functions themselves free of any service-construction concerns.
    """
    global _service
    _service = service
    tools_import.configure(service)
    tools_risk.configure(service)
    tools_watchlist.configure(service)
    tools_journal.configure(journal_service)


def _require_service() -> PortfolioService:
    if _service is None:
        raise RuntimeError("portfolio.tools: configure(service) was not called")
    return _service


async def portfolio_add_position(
    ticker: str,
    shares: float,
    purchase_price: float,
    purchase_date: str | None = None,
    notes: str | None = None,
    user_id: str = "default",
    portfolio_name: str = "My Portfolio",
) -> dict[str, Any]:
    """Record a stock or ETF purchase in the local portfolio.

    Use this for one purchase, or to add shares to a ticker already held. It only
    keeps a record and never sends an order to a broker. For a file with several
    holdings use portfolio_import_positions. To log a trade with its reason and exit,
    without changing the portfolio, use portfolio_journal_add_trade.

    If the ticker is already held, the average cost becomes total cost divided by
    total shares, and the earlier purchase date and the first notes are kept. Every
    call adds shares, so do not repeat one that succeeded. To correct a mistake,
    remove the whole position with portfolio_remove_position and enter it again.

    Returns `position`: ticker, shares, average cost per share, total cost, purchase
    date, notes, and sector. Shares and costs are decimal strings. The sector comes
    from Yahoo Finance and is null when none is found.

    Args:
        ticker: Stock or ETF symbol, for example AAPL, SPY, or BRK.B. Symbols with an
            exchange suffix, such as VOD.L, are rejected. Nothing checks that the
            symbol exists, so a mistyped one is saved.
        shares: Number of shares bought, above 0 and at most 1,000,000,000. Fractions
            are allowed.
        purchase_price: Price paid per share, not the total, in US dollars. Above 0
            and at most 1,000,000.
        purchase_date: Date bought, as YYYY-MM-DD. Default: today.
        notes: Free text to keep with the position. Ignored when the ticker is already
            held. Default: none.
        user_id: Label for the owner of the portfolio, matched exactly. Default
            "default". It is not a login.
        portfolio_name: Portfolio name, matched exactly, including upper and lower
            case. Default "My Portfolio". It is created if it does not exist.
    """
    try:
        service = _require_service()
        position = await service.add_position(
            user_id,
            portfolio_name,
            ticker,
            Decimal(str(shares)),
            Decimal(str(purchase_price)),
            purchase_date,
            notes,
        )
        return {"status": "success", "position": position.model_dump(mode="json")}
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_get_my_portfolio(
    user_id: str = "default",
    portfolio_name: str = "My Portfolio",
) -> dict[str, Any]:
    """List the positions in one saved portfolio with prices and profit or loss.

    Use this for "what do I own" and "how are my holdings doing". For sector
    concentration and value at risk use portfolio_get_risk_dashboard. To check the
    holdings against risk limits use portfolio_get_risk_alerts.

    Returns `positions`, each with ticker, shares, average cost, total cost, purchase
    date, notes, sector, current price, current value, and unrealized profit or loss
    in dollars and percent (shares and costs are decimal strings); `metrics`, with
    total invested, total value, profit or loss, and number of positions; and
    `sector_exposure`, each sector's share of total value as a fraction.

    Positions are what the user recorded here, not a brokerage account. Prices come
    from Yahoo Finance, can be delayed, and are cached for about a minute. If one
    cannot be fetched, that position's price fields are null and the totals count it
    at average cost.

    Args:
        user_id: Label for the owner of the portfolio, matched exactly. Default
            "default". It is not a login.
        portfolio_name: Portfolio name, matched exactly, including upper and lower
            case. Default "My Portfolio". A name with no saved positions returns
            success, an empty list, and `saved_portfolios`: the names of this user's
            portfolios that do have positions.
    """
    try:
        service = _require_service()
        snapshot = await service.get_portfolio(user_id, portfolio_name)
        payload = snapshot.model_dump(mode="json")
        if not snapshot.positions:
            payload["saved_portfolios"] = await service.list_portfolio_names(user_id)
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_remove_position(
    ticker: str,
    shares: float | None = None,
    user_id: str = "default",
    portfolio_name: str = "My Portfolio",
) -> dict[str, Any]:
    """Remove some or all shares of one holding from the local portfolio.

    Without `shares`, or with more shares than are held, the whole position is deleted
    with its cost, purchase date, and notes. There is no undo. Removing part of a
    holding leaves its average cost per share unchanged. Repeating a partial removal
    removes more shares.

    Use this to record a sale or fix a mistaken entry. It never sends an order to a
    broker, and it does not record a sale price or realized profit. For a trade logged
    in the journal, save the result with portfolio_journal_close_trade. To delete
    every position use portfolio_clear_portfolio.

    Returns `ticker`, `shares_removed`, and `position_fully_closed`. A ticker that is
    not held returns an error and changes nothing.

    Args:
        ticker: Symbol of the holding, as portfolio_get_my_portfolio shows it.
        shares: Number of shares to remove, above 0. Fractions are allowed. Default:
            the whole position.
        user_id: Label for the owner of the portfolio, matched exactly. Default
            "default". It is not a login.
        portfolio_name: Portfolio name, matched exactly, including upper and lower
            case. Default "My Portfolio". A name with no saved positions returns an
            error.
    """
    try:
        service = _require_service()
        result = await service.remove_position(
            user_id,
            portfolio_name,
            ticker,
            Decimal(str(shares)) if shares is not None else None,
        )
        payload = result.model_dump(mode="json")
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_clear_portfolio(
    confirm: bool = False,
    user_id: str = "default",
    portfolio_name: str = "My Portfolio",
) -> dict[str, Any]:
    """Delete every position in one portfolio.

    This is permanent: there is no undo and no backup. Show the user what
    portfolio_get_my_portfolio returns, and call this with `confirm=True` only after
    they agree. Without it, nothing is deleted and the call returns an error.

    Only the positions in the named portfolio are deleted. Other portfolios,
    watchlists, and the trade journal stay, and nothing is sold at a broker. To delete
    or reduce one holding use portfolio_remove_position.

    Returns `positions_cleared`, the number of positions deleted.

    Args:
        confirm: Must be True to delete. Default False, which only returns an error.
        user_id: Label for the owner of the portfolio, matched exactly. Default
            "default". It is not a login.
        portfolio_name: Portfolio name, matched exactly, including upper and lower
            case. Default "My Portfolio". A name with no saved positions returns
            success with 0 cleared.
    """
    if not confirm:
        return {
            "status": "error",
            "error": "Must set confirm=True to clear portfolio",
        }
    try:
        service = _require_service()
        count = await service.clear_portfolio(user_id, portfolio_name)
        return {"status": "success", "positions_cleared": count}
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def _my_holdings_resource() -> str:
    """`portfolio://my-holdings`: the default portfolio's live-priced
    snapshot, for AI context rather than direct user invocation."""
    try:
        service = _require_service()
        snapshot = await service.get_portfolio(
            service.settings.default_user_id, service.settings.default_portfolio_name
        )
        payload = snapshot.model_dump(mode="json")
        payload["status"] = "success"
        payload["uri"] = "portfolio://my-holdings"
        payload["description"] = "Your current stock portfolio with live prices and P&L"
        payload["mimeType"] = "application/json"
        return json.dumps(payload)
    except Exception as exc:
        return json.dumps(
            {
                "status": "error",
                "error": str(exc),
                "uri": "portfolio://my-holdings",
                "description": "Failed to retrieve portfolio holdings",
            }
        )


_ONLINE_READ_TOOLS = (
    (portfolio_get_my_portfolio, "Get portfolio holdings and profit"),
    (portfolio_risk_adjusted_analysis, "Size a trade from volatility"),
    (portfolio_compare_tickers, "Compare stock performance"),
    (portfolio_correlation_analysis, "Measure correlation between stocks"),
    (portfolio_get_risk_dashboard, "Get sector concentration and value at risk"),
    (portfolio_check_position_risk, "Preview a purchase's effect on risk"),
    (portfolio_get_regime_adjusted_sizing, "Size a trade by stop and market regime"),
    (portfolio_get_risk_alerts, "Check holdings against risk limits"),
    (portfolio_watchlist_brief, "Show a watchlist with prices"),
)
_LOCAL_READ_TOOLS = (
    (portfolio_watchlist_list, "List watchlists"),
    (portfolio_journal_list_trades, "List journal trades"),
    (portfolio_journal_review, "Get one journal trade"),
    (portfolio_get_strategy_performance, "Get journal results by strategy"),
)
_WRITE_TOOLS = (
    (portfolio_add_position, "Record a stock purchase", _ADD_POSITION_ANNOTATIONS),
    (
        portfolio_import_positions,
        "Import holdings from a broker CSV",
        _IMPORT_ANNOTATIONS,
    ),
    (portfolio_remove_position, "Remove shares or a position", _REMOVE_ANNOTATIONS),
    (portfolio_clear_portfolio, "Delete all positions", _REPEATABLE_ANNOTATIONS),
    (portfolio_watchlist_create, "Create a watchlist", _LOCAL_ADD_ANNOTATIONS),
    (portfolio_watchlist_add, "Add a symbol to a watchlist", _LOCAL_ADD_ANNOTATIONS),
    (
        portfolio_watchlist_remove,
        "Remove a symbol from a watchlist",
        _REPEATABLE_ANNOTATIONS,
    ),
    (portfolio_watchlist_delete, "Delete a watchlist", _REPEATABLE_ANNOTATIONS),
    (portfolio_journal_add_trade, "Log a journal trade", _LOCAL_ADD_ANNOTATIONS),
    (portfolio_journal_close_trade, "Close a journal trade", _LOCAL_ADD_ANNOTATIONS),
    (
        portfolio_journal_update_trade,
        "Correct a journal trade",
        _REPEATABLE_ANNOTATIONS,
    ),
    (
        portfolio_journal_delete_trade,
        "Delete a journal trade",
        _REPEATABLE_ANNOTATIONS,
    ),
)


def register(mcp: FastMCP) -> None:
    """Register all twenty-five portfolio tools plus the `portfolio://my-holdings`
    resource on `mcp`, with honest annotations."""
    for fn, title in _ONLINE_READ_TOOLS:
        mcp.tool(name=fn.__name__, title=title, annotations=_ONLINE_READ_ANNOTATIONS)(
            fn
        )
    for fn, title in _LOCAL_READ_TOOLS:
        mcp.tool(name=fn.__name__, title=title, annotations=_LOCAL_READ_ANNOTATIONS)(fn)
    for fn, title, annotations in _WRITE_TOOLS:
        mcp.tool(name=fn.__name__, title=title, annotations=annotations)(fn)
    mcp.resource("portfolio://my-holdings")(_my_holdings_resource)
