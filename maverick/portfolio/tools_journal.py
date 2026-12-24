"""Trade-journal MCP tool functions, split out of `tools.py` purely to stay
under the package's 500-line-per-file cap
(`tests/structure/test_harness_rules.py`) -- `tools.py` was already close to
the cap before these tools existed. Same layer as `tools.py` in the
layers contract (`tools : tools_journal`, colon-joined siblings, mirrors
`backtesting.tools : backtesting.tools_ml : backtesting.tools_support`).

Owns its own `_journal_service` global and `configure`/`_require_journal_
service` pair rather than sharing `tools.py`'s: `JournalService` is a
standalone domain service unrelated to `PortfolioService` (see
`service_journal.py`'s module docstring for why it isn't composed inside
`PortfolioService`), so there is no shared state to thread through, and
keeping it here avoids a circular import (`tools.py` imports the tool
functions from this module; this module needs nothing back from
`tools.py`). `tools.py`'s own `configure()` forwards its optional
`journal_service` argument to `configure()` here.
"""

from datetime import datetime
from decimal import Decimal
from typing import Annotated, Any

from pydantic import Field

from maverick.portfolio.service_journal import JournalService
from maverick.portfolio.types import JournalEntryPayload

# The enum is only for the client to read. `Literal` would also reject "LONG",
# which the service accepts, and would turn its error result into a failed call.
_Side = Annotated[str, Field(json_schema_extra={"enum": ["long", "short"]})]
_TradeStatus = Annotated[str, Field(json_schema_extra={"enum": ["open", "closed"]})]

_journal_service: JournalService | None = None


def configure(journal_service: JournalService | None) -> None:
    global _journal_service
    _journal_service = journal_service


def _require_journal_service() -> JournalService:
    if _journal_service is None:
        raise RuntimeError(
            "portfolio.tools: configure(service, journal_service) was not "
            "called with a journal_service"
        )
    return _journal_service


def _trade_payload(entry: JournalEntryPayload) -> dict[str, Any]:
    """Dump a journal entry for a tool result. The result's `status` is the
    call's success flag, so the trade's own open/closed status moves to
    `trade_status` instead of being overwritten."""
    payload = entry.model_dump(mode="json")
    payload["trade_status"] = payload["status"]
    payload["status"] = "success"
    return payload


def _decimal(value: float | None) -> Decimal | None:
    return None if value is None else Decimal(str(value))


def _check_date(name: str, value: str | None) -> None:
    if value is None:
        return
    try:
        datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(
            f"{name} must be an ISO 8601 date or datetime, for example 2026-03-15 or "
            f"2026-03-15T14:30:00Z; got {value!r}"
        ) from None


async def portfolio_journal_add_trade(
    symbol: str,
    side: _Side,
    entry_price: float,
    shares: float,
    rationale: str | None = None,
    tags: list[str] | None = None,
    notes: str | None = None,
    entry_date: str | None = None,
) -> dict[str, Any]:
    """Log a new open trade in the trade journal, with the reason for it.

    Use this to track why a trade was made and how it turned out. The journal is
    separate from the portfolio: this adds no position and sends no order to a broker.
    To record a holding use portfolio_add_position.

    Returns the saved trade. Keep its `id` for portfolio_journal_close_trade.
    `trade_status` is "open"; `status` is only the result of this call. Every call
    logs another trade, so do not repeat one that succeeded. To fix a mistake use
    portfolio_journal_update_trade or portfolio_journal_delete_trade. Nothing checks
    that the symbol exists. Writes only to the local database.

    Args:
        symbol: Stock or ETF symbol, for example AAPL. Saved in upper case, without
            spaces around it. A blank one returns an error.
        side: "long" or "short". Upper or lower case both work.
        entry_price: Price per share at entry, above 0.
        shares: Number of shares, above 0, also for a short trade. Fractions are
            allowed.
        rationale: Why the trade was made. Default: none.
        tags: Strategy labels, for example ["breakout", "earnings"].
            portfolio_get_strategy_performance groups closed trades by these, so use
            the same spelling and case each time. Default: none.
        notes: Any other text. Default: none. More can be added when closing.
        entry_date: When the trade was made, as an ISO 8601 date or datetime, for
            example 2026-03-15 or 2026-03-15T14:30:00Z. Without a time zone it is read
            as UTC. Default: now.
    """
    try:
        _check_date("entry_date", entry_date)
        journal_service = _require_journal_service()
        entry = await journal_service.add_trade(
            symbol=symbol,
            side=side,
            entry_price=Decimal(str(entry_price)),
            shares=Decimal(str(shares)),
            entry_date=entry_date,
            rationale=rationale,
            tags=tags,
            notes=notes,
        )
        return _trade_payload(entry)
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_journal_close_trade(
    entry_id: int,
    exit_price: float,
    notes: str | None = None,
) -> dict[str, Any]:
    """Close an open journal trade at an exit price and save its profit or loss.

    `pnl` is (exit - entry) x shares for a long trade and (entry - exit) x shares for
    a short one, rounded to cents, without fees. The statistics in
    portfolio_get_strategy_performance are updated for each of the trade's tags.

    A closed trade cannot be reopened. This closes the whole trade, with no partial
    close, and sets the exit date to the time of the call. To correct the price or
    date afterwards use portfolio_journal_update_trade, and to delete the trade use
    portfolio_journal_delete_trade. It does not change portfolio holdings and sends no
    order: to record the sale of a holding use portfolio_remove_position.

    Returns the trade with `exit_price`, `exit_date`, `pnl`, and `trade_status`
    "closed". An unknown ID, or a trade that is already closed, returns an error and
    changes nothing. Writes only to the local database.

    Args:
        entry_id: ID of the open trade, from portfolio_journal_add_trade or
            portfolio_journal_list_trades.
        exit_price: Price per share at exit, above 0.
        notes: Text to add below the trade's existing notes. Default: notes are left
            as they are.
    """
    try:
        journal_service = _require_journal_service()
        entry = await journal_service.close_trade(
            entry_id=entry_id,
            exit_price=Decimal(str(exit_price)),
            notes=notes,
        )
        return _trade_payload(entry)
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_journal_update_trade(
    entry_id: int,
    symbol: str | None = None,
    side: _Side | None = None,
    entry_price: float | None = None,
    shares: float | None = None,
    entry_date: str | None = None,
    exit_price: float | None = None,
    exit_date: str | None = None,
    rationale: str | None = None,
    tags: list[str] | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Correct a mistake in one journal trade, open or closed.

    Use this when a saved detail is wrong. To record an exit use
    portfolio_journal_close_trade. To remove a trade that should not be there use
    portfolio_journal_delete_trade.

    Only the fields given change. Each one replaces the saved value, which is not
    kept, so to add to the notes or tags send the old ones too. For a closed trade,
    `pnl` is recalculated and the statistics in portfolio_get_strategy_performance are
    updated for its old and new tags. It cannot reopen a closed trade, and an open one
    cannot get an exit price or date here. Portfolio holdings are not changed.

    Returns the whole trade as saved. `trade_status` is "open" or "closed"; `status`
    is only the result of this call. An unknown ID, an invalid value, or no field to
    change returns an error and changes nothing. Writes only to the local database.

    Args:
        entry_id: ID of the trade, from portfolio_journal_list_trades.
        symbol: Corrected symbol, for example AAPL. Saved in upper case, without
            spaces around it. Default: no change.
        side: "long" or "short". Upper or lower case both work. Default: no change.
        entry_price: Corrected price per share at entry, above 0. Default: no change.
        shares: Corrected number of shares, above 0. Default: no change.
        entry_date: Corrected entry date, as an ISO 8601 date or datetime, for example
            2026-03-15 or 2026-03-15T14:30:00Z. Without a time zone it is read as UTC,
            and without a time as midnight. Default: no change.
        exit_price: Corrected price per share at exit, above 0. Only for a closed
            trade. Default: no change.
        exit_date: Corrected exit date, in the same form as `entry_date` and not
            before it. Only for a closed trade. Default: no change.
        rationale: New reason for the trade. An empty text clears it. Default: no
            change.
        tags: The full new list of strategy labels. An empty list removes them all.
            Default: no change.
        notes: New notes. An empty text clears them. Default: no change.
    """
    try:
        _check_date("entry_date", entry_date)
        _check_date("exit_date", exit_date)
        journal_service = _require_journal_service()
        entry = await journal_service.update_trade(
            entry_id,
            symbol=symbol,
            side=side,
            entry_price=_decimal(entry_price),
            shares=_decimal(shares),
            entry_date=entry_date,
            exit_price=_decimal(exit_price),
            exit_date=exit_date,
            rationale=rationale,
            tags=tags,
            notes=notes,
        )
        return _trade_payload(entry)
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_journal_delete_trade(entry_id: int) -> dict[str, Any]:
    """Delete one trade from the trade journal.

    Use this for a trade that was logged twice or by mistake. To fix a wrong detail
    use portfolio_journal_update_trade, and to record an exit use
    portfolio_journal_close_trade. There is no undo: show the user the trade with
    portfolio_journal_review, and delete it only after they agree.

    Deleting a closed trade also takes it out of the statistics in
    portfolio_get_strategy_performance, for each of its tags. Portfolio holdings are
    not changed: to remove one use portfolio_remove_position.

    Returns the deleted trade with all its fields. `trade_status` is "open" or
    "closed"; `status` is only the result of this call. An unknown ID returns an error
    and deletes nothing. A new trade can get the ID of a deleted one, so look the ID
    up again before using it. Changes only the local database.

    Args:
        entry_id: ID of the trade to delete, from portfolio_journal_list_trades.
    """
    try:
        journal_service = _require_journal_service()
        return _trade_payload(await journal_service.delete_trade(entry_id))
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_journal_list_trades(
    symbol: str | None = None,
    status: _TradeStatus | None = None,
    strategy_tag: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """List trades from the trade journal, newest entry date first.

    Use this to look through past trades or to find the `id` needed to review, close,
    correct, or delete one. For win and loss counts and expectancy by strategy use
    portfolio_get_strategy_performance. For shares held now use
    portfolio_get_my_portfolio: the journal is a separate record.

    Returns `trades` and `count`, the number returned, which `limit` can cut short.
    Each trade has its id, symbol, side, entry and exit price, shares, entry and exit
    date (UTC), rationale, tags, notes, `pnl` in dollars (null while open), and
    `status`. `r_multiple` is always null.

    A trade must match every filter given. No match returns an empty list, not an
    error. Reads only the local database.

    Args:
        symbol: Return only this symbol, spelled as it was logged, so BRK.B does not
            find BRK-B. Upper or lower case both work. Default: every symbol.
        status: "open" or "closed", in lower case. Any other value matches nothing.
            Default: both.
        strategy_tag: Return only trades with this tag, matched exactly, including
            upper and lower case. Default: every trade.
        limit: Largest number of trades to return, 1 or more. Default 50.
    """
    try:
        journal_service = _require_journal_service()
        entries = await journal_service.list_trades(
            symbol=symbol, status=status, strategy_tag=strategy_tag, limit=limit
        )
        return {
            "status": "success",
            "trades": [entry.model_dump(mode="json") for entry in entries],
            "count": len(entries),
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_journal_review(entry_id: int) -> dict[str, Any]:
    """Get one journal trade by its ID, with its percent gain or loss.

    Use this for the details of a single trade. To find its ID or to see several
    trades use portfolio_journal_list_trades. For results across a strategy use
    portfolio_get_strategy_performance.

    Returns the same fields as the list (symbol, side, prices, shares, dates,
    rationale, tags, notes, and `pnl` in dollars) plus `pnl_pct`, the percent gain or
    loss on the entry price, positive for a gain on long and short trades alike. Both
    are null while the trade is open. Here `trade_status` is "open" or "closed", and
    `status` is only the result of this call.

    It does not judge the trade. An unknown ID returns `found` false, not an error.
    Reads only the local database.

    Args:
        entry_id: ID of the trade, from portfolio_journal_list_trades or
            portfolio_journal_add_trade.
    """
    try:
        journal_service = _require_journal_service()
        review = await journal_service.review_trade(entry_id)
        if review is None:
            return {"status": "success", "found": False, "entry_id": entry_id}
        payload = _trade_payload(review)
        payload["found"] = True
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_get_strategy_performance(
    strategy_tag: str | None = None,
    compare: bool = False,
) -> dict[str, Any]:
    """Get win, loss, and expectancy statistics for journal trades by strategy tag.

    Use this for "how is my breakout strategy doing", or set `compare` to rank every
    strategy. It covers trades logged in the journal: to test a strategy on past
    prices use backtesting_run_backtest, if it is installed. To see the trades
    themselves use portfolio_journal_list_trades.

    Returns, over all closed trades with the tag, `win_count`, `loss_count`,
    `total_trades` (without break-even trades), `total_pnl`, `avg_win`, `avg_loss` (a
    positive number), `expectancy` (average dollars per win or loss), and
    `profit_factor` (total won divided by total lost), which is null when the tag has
    no losing trades. With `compare`, returns `strategies`, each with these fields and
    a `rank`, highest expectancy first.

    Statistics are saved when a tagged trade is closed, and updated when a closed one
    is corrected or deleted. A tag with no closed trades returns `found` false. Reads
    only the local database.

    Args:
        strategy_tag: Tag to report on, matched exactly, including upper and lower
            case. Required unless `compare` is True, and ignored when it is.
        compare: True returns every tag, ranked. Default False, which reports on one
            tag.
    """
    try:
        journal_service = _require_journal_service()
        if compare:
            strategies = await journal_service.compare_strategies()
            return {
                "status": "success",
                "mode": "comparison",
                "strategies": [
                    {
                        "rank": i + 1,
                        "total_trades": s.win_count + s.loss_count,
                        **s.model_dump(mode="json"),
                    }
                    for i, s in enumerate(strategies)
                ],
                "count": len(strategies),
            }

        if not strategy_tag:
            return {
                "status": "error",
                "error": "strategy_tag is required when compare is False",
            }

        perf = await journal_service.get_strategy_performance(strategy_tag)
        if perf is None:
            return {
                "status": "success",
                "mode": "single",
                "found": False,
                "strategy_tag": strategy_tag,
                "message": (
                    "No performance data found. Close some trades with this tag first."
                ),
            }
        payload = perf.model_dump(mode="json")
        payload["total_trades"] = perf.win_count + perf.loss_count
        payload["status"] = "success"
        payload["mode"] = "single"
        payload["found"] = True
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}
