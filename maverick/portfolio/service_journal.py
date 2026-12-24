"""Trade-journal service, split into its own top-level domain service rather
than a `service.py`-composed sibling: `service.py` is already at the
package's 500-line file-size cap (`tests/structure/test_harness_rules.py`,
see its own module docstring), leaving no room to add even one delegate
method there the way `service_risk.py`/`service_watchlist.py` were wired
in. `JournalService` is therefore fully standalone -- own engine, own
lazily-created schema, own session factory -- constructed and configured
independently in `maverick.portfolio.tools` (mirrors `PortfolioService`'s
own shape) instead of composed inside it. It still sits on the same layer
as `service.py`/`service_risk.py`/`service_watchlist.py` in the layers
contract (siblings, non-independent) since it imports the same lower
layers (`journal.py`, `config.py`, `types.py`).

Decimal discipline matches the rest of this domain (see `ledger.py`):
`entry_price`/`exit_price` are ingressed as `Decimal` by the caller
(`tools.py`, `Decimal(str(x))`) and every money computation here (pnl,
pnl_pct, and each strategy-performance aggregate) is done via `Decimal`
quantized to 0.01 with `ROUND_HALF_UP`. Unit prices and shares remain
unquantized until the persistence layer converts them to legacy `Float`
storage and payloads -- `journal_entries`/`strategy_performance` are
legacy-shaped `Float` columns, not `Numeric` (see `journal.py`'s module
docstring), so Decimal never touches the database directly. `shares` is
`Decimal(str(x))`-ingressed but left unquantized (a quantity, not money),
matching `ledger.py`'s own `PositionPayload.shares` convention.

Strategy-performance recompute (`_recompute_strategy`) ports legacy
`StrategyTracker.recompute`: it re-aggregates from every closed, tagged
trade each time (not an incremental running total), matching legacy's
read-all-then-aggregate approach -- correct at personal-use scale. One
difference: legacy reported an infinite profit factor for a tag without
losing trades, which JSON cannot carry, so here it is None.
"""

import asyncio
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from maverick.platform.db import ensure_schema, read_only_session_scope, session_scope
from maverick.platform.telemetry import get_logger
from maverick.portfolio import journal
from maverick.portfolio.config import PortfolioSettings, get_portfolio_settings
from maverick.portfolio.types import (
    JournalEntryPayload,
    JournalTradeReview,
    StrategyPerformancePayload,
    clean_symbol,
)

logger = get_logger(__name__)

_MONEY_QUANT = Decimal("0.01")


def _to_decimal(value: float | None) -> Decimal:
    return Decimal(str(value)) if value is not None else Decimal("0")


def _quantize(value: Decimal) -> Decimal:
    return value.quantize(_MONEY_QUANT, rounding=ROUND_HALF_UP)


def _validate_positive(value: Decimal, name: str) -> None:
    if not value.is_finite() or value <= 0:
        raise ValueError(f"{name} must be finite and greater than zero")


def _resolve_date(value: str | None) -> datetime:
    """Treat date-only/naive dates as UTC; normalize offsets before storage.

    SQLite drops timezone information, so legacy naive stored dates must
    also be interpreted as UTC when checking the entry/exit ordering.
    """
    parsed = datetime.fromisoformat(value) if value is not None else datetime.now(UTC)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _normalize_side(value: str) -> str:
    side = value.lower()
    if side not in {"long", "short"}:
        raise ValueError("side must be long or short")
    return side


def _profit(
    side: str, entry_price: Decimal, exit_price: Decimal, shares: Decimal
) -> Decimal:
    per_share = exit_price - entry_price if side == "long" else entry_price - exit_price
    return _quantize(per_share * shares)


def _recompute_strategy(session: Session, strategy_tag: str) -> None:
    """Save the tag's statistics from its closed trades, or delete them when
    none are left. The caller holds `journal.lock_journal`."""
    closed = journal.read_closed_trades(session)
    tagged = [e for e in closed if strategy_tag in (e.tags or [])]
    if not tagged:
        journal.delete_strategy_performance(session, strategy_tag)
        return

    wins = [e for e in tagged if _to_decimal(e.pnl) > 0]
    losses = [e for e in tagged if _to_decimal(e.pnl) < 0]
    win_count = len(wins)
    loss_count = len(losses)
    total_trades = win_count + loss_count

    total_pnl_dec = sum((_to_decimal(e.pnl) for e in tagged), Decimal("0"))
    total_win_pnl_dec = sum((_to_decimal(e.pnl) for e in wins), Decimal("0"))
    total_loss_pnl_dec = sum((_to_decimal(e.pnl) for e in losses), Decimal("0"))

    avg_win_dec = (
        _quantize(total_win_pnl_dec / win_count) if win_count > 0 else Decimal("0.00")
    )
    avg_loss_dec = (
        _quantize(abs(total_loss_pnl_dec) / loss_count)
        if loss_count > 0
        else Decimal("0.00")
    )

    if total_trades > 0:
        win_rate = Decimal(win_count) / Decimal(total_trades)
        loss_rate = Decimal(loss_count) / Decimal(total_trades)
        expectancy_dec = _quantize(
            (win_rate * avg_win_dec) - (loss_rate * avg_loss_dec)
        )
    else:
        expectancy_dec = Decimal("0.00")

    profit_factor = (
        float(_quantize(total_win_pnl_dec / abs(total_loss_pnl_dec)))
        if loss_count > 0
        else None
    )

    journal.upsert_strategy_performance(
        session,
        strategy_tag,
        period="all_time",
        win_count=win_count,
        loss_count=loss_count,
        total_pnl=float(_quantize(total_pnl_dec)),
        avg_win=float(avg_win_dec),
        avg_loss=float(avg_loss_dec),
        expectancy=float(expectancy_dec),
        profit_factor=profit_factor,
    )


class JournalService:
    """Domain service: trade CRUD plus strategy-performance analytics. Owns
    the `journal_entries`/`strategy_performance` schema, created lazily on
    first async call (matches `PortfolioService`'s own pattern)."""

    def __init__(
        self, engine: Engine, settings: PortfolioSettings | None = None
    ) -> None:
        self._engine = engine
        self._settings = settings or get_portfolio_settings()
        self._session_factory = sessionmaker(bind=engine)
        self._schema_ready = False
        self._schema_lock = asyncio.Lock()

    @property
    def settings(self) -> PortfolioSettings:
        return self._settings

    async def _ensure_schema(self) -> None:
        if self._schema_ready:
            return
        async with self._schema_lock:
            if self._schema_ready:
                return
            await asyncio.to_thread(ensure_schema, self._engine, journal.METADATA)
            self._schema_ready = True

    # -- writes -------------------------------------------------------------

    @contextmanager
    def _write_scope(self) -> Generator[Session, None, None]:
        """A transaction that no other change to trades or statistics overlaps."""
        with session_scope(self._session_factory, sqlite_immediate=True) as session:
            journal.lock_journal(session)
            yield session

    async def add_trade(
        self,
        symbol: str,
        side: str,
        entry_price: Decimal,
        shares: Decimal,
        entry_date: str | None = None,
        rationale: str | None = None,
        tags: list[str] | None = None,
        notes: str | None = None,
    ) -> JournalEntryPayload:
        normalized_side = _normalize_side(side)
        _validate_positive(entry_price, "entry_price")
        _validate_positive(shares, "shares")
        resolved_date = _resolve_date(entry_date)
        await self._ensure_schema()

        def _write() -> JournalEntryPayload:
            with session_scope(self._session_factory) as session:
                return journal.insert_trade(
                    session,
                    symbol=symbol,
                    side=normalized_side,
                    entry_price=entry_price,
                    shares=shares,
                    entry_date=resolved_date,
                    rationale=rationale,
                    tags=list(tags) if tags else [],
                    notes=notes,
                )

        return await asyncio.to_thread(_write)

    async def close_trade(
        self,
        entry_id: int,
        exit_price: Decimal,
        exit_date: str | None = None,
        notes: str | None = None,
    ) -> JournalEntryPayload:
        _validate_positive(exit_price, "exit_price")
        resolved_exit_date = _resolve_date(exit_date)
        await self._ensure_schema()

        def _write() -> tuple[JournalEntryPayload, list[str]]:
            with self._write_scope() as session:
                entry = journal.read_trade(session, entry_id)
                if entry is None:
                    raise ValueError(f"JournalEntry {entry_id} not found")
                if entry.status == "closed":
                    raise ValueError(f"JournalEntry {entry_id} is already closed")
                if resolved_exit_date < _resolve_date(entry.entry_date):
                    raise ValueError("exit_date must not precede entry_date")

                pnl_dec = _profit(
                    entry.side,
                    _to_decimal(entry.entry_price),
                    exit_price,
                    _to_decimal(entry.shares),
                )

                # Matches legacy: notes only change when the caller actually
                # supplies new ones; otherwise the existing value survives.
                merged_notes = entry.notes
                if notes:
                    existing = entry.notes or ""
                    merged_notes = f"{existing}\n{notes}".strip() if existing else notes

                updated = journal.update_trade_close(
                    session,
                    entry_id,
                    exit_price=exit_price,
                    exit_date=resolved_exit_date,
                    pnl=pnl_dec,
                    notes=merged_notes,
                )
                return updated, list(updated.tags or [])

        updated, tags = await asyncio.to_thread(_write)

        def _recompute(tag: str) -> None:
            with self._write_scope() as session:
                _recompute_strategy(session, tag)

        for tag in tags:
            try:
                await asyncio.to_thread(_recompute, tag)
            except Exception:
                logger.warning(
                    "journal: failed to recompute strategy %s", tag, exc_info=True
                )

        return updated

    async def update_trade(
        self,
        entry_id: int,
        *,
        symbol: str | None = None,
        side: str | None = None,
        entry_price: Decimal | None = None,
        shares: Decimal | None = None,
        entry_date: str | None = None,
        exit_price: Decimal | None = None,
        exit_date: str | None = None,
        rationale: str | None = None,
        tags: list[str] | None = None,
        notes: str | None = None,
    ) -> JournalEntryPayload:
        """Correct a trade. None leaves a field as it is; an empty text or
        list clears it. A closed trade's profit and the statistics of its old
        and new tags change in the same transaction."""
        changes: dict[str, Any] = {}
        if symbol is not None:
            changes["symbol"] = clean_symbol(symbol)
        if side is not None:
            changes["side"] = _normalize_side(side)
        for name, number in (
            ("entry_price", entry_price),
            ("shares", shares),
            ("exit_price", exit_price),
        ):
            if number is not None:
                _validate_positive(number, name)
                changes[name] = number
        for name, moment in (("entry_date", entry_date), ("exit_date", exit_date)):
            if moment is not None:
                changes[name] = _resolve_date(moment)
        for name, words in (("rationale", rationale), ("notes", notes)):
            if words is not None:
                changes[name] = words or None
        if tags is not None:
            changes["tags"] = list(tags)
        if not changes:
            raise ValueError("There is nothing to change: give at least one field")
        await self._ensure_schema()

        def _write() -> JournalEntryPayload:
            with self._write_scope() as session:
                entry = journal.read_trade(session, entry_id)
                if entry is None:
                    raise ValueError(f"JournalEntry {entry_id} not found")
                if entry.status != "closed":
                    if changes.keys() & {"exit_price", "exit_date"}:
                        raise ValueError(
                            f"JournalEntry {entry_id} is still open, so it has no exit "
                            "to correct: close it with portfolio_journal_close_trade"
                        )
                    return journal.update_trade(session, entry_id, changes)

                if changes.keys() & {"entry_date", "exit_date"}:
                    entered = changes.get("entry_date", _resolve_date(entry.entry_date))
                    exited = changes.get("exit_date", _resolve_date(entry.exit_date))
                    if exited < entered:
                        raise ValueError("exit_date must not precede entry_date")
                values = dict(changes)
                if changes.keys() & {"side", "entry_price", "exit_price", "shares"}:
                    values["pnl"] = _profit(
                        changes.get("side", entry.side),
                        changes.get("entry_price", _to_decimal(entry.entry_price)),
                        changes.get("exit_price", _to_decimal(entry.exit_price)),
                        changes.get("shares", _to_decimal(entry.shares)),
                    )
                updated = journal.update_trade(session, entry_id, values)
                for tag in {*entry.tags, *updated.tags}:
                    _recompute_strategy(session, tag)
                return updated

        return await asyncio.to_thread(_write)

    async def delete_trade(self, entry_id: int) -> JournalEntryPayload:
        """Delete a trade and return it, updating its tags' statistics in the
        same transaction."""
        await self._ensure_schema()

        def _write() -> JournalEntryPayload:
            with self._write_scope() as session:
                entry = journal.read_trade(session, entry_id)
                if entry is None:
                    raise ValueError(f"JournalEntry {entry_id} not found")
                journal.delete_trade(session, entry_id)
                if entry.status == "closed":
                    for tag in set(entry.tags):
                        _recompute_strategy(session, tag)
                return entry

        return await asyncio.to_thread(_write)

    # -- reads ------------------------------------------------------------

    async def list_trades(
        self,
        symbol: str | None = None,
        status: str | None = None,
        strategy_tag: str | None = None,
        limit: int | None = None,
    ) -> list[JournalEntryPayload]:
        resolved_limit = (
            limit if limit is not None else self._settings.journal_list_default_limit
        )
        if resolved_limit < 1:
            raise ValueError(f"limit must be 1 or more, got {resolved_limit}")
        await self._ensure_schema()

        def _read() -> list[JournalEntryPayload]:
            with read_only_session_scope(self._session_factory) as session:
                return journal.read_trades(session, symbol, status)

        entries = await asyncio.to_thread(_read)
        if strategy_tag is not None:
            entries = [e for e in entries if strategy_tag in (e.tags or [])]
        return entries[:resolved_limit]

    async def get_trade(self, entry_id: int) -> JournalEntryPayload | None:
        await self._ensure_schema()

        def _read() -> JournalEntryPayload | None:
            with read_only_session_scope(self._session_factory) as session:
                return journal.read_trade(session, entry_id)

        return await asyncio.to_thread(_read)

    async def review_trade(self, entry_id: int) -> JournalTradeReview | None:
        """Full trade detail plus `pnl_pct` (legacy `journal_trade_review`,
        side-aware, `None` unless the trade is closed)."""
        entry = await self.get_trade(entry_id)
        if entry is None:
            return None

        pnl_pct: float | None = None
        if entry.exit_price is not None and entry.entry_price:
            entry_price_dec = _to_decimal(entry.entry_price)
            exit_price_dec = _to_decimal(entry.exit_price)
            if entry.side == "long":
                pct = (exit_price_dec - entry_price_dec) / entry_price_dec * 100
            else:
                pct = (entry_price_dec - exit_price_dec) / entry_price_dec * 100
            pnl_pct = float(_quantize(pct))

        return JournalTradeReview(**entry.model_dump(), pnl_pct=pnl_pct)

    async def get_strategy_performance(
        self, strategy_tag: str
    ) -> StrategyPerformancePayload | None:
        await self._ensure_schema()

        def _read() -> StrategyPerformancePayload | None:
            with read_only_session_scope(self._session_factory) as session:
                return journal.read_strategy_performance(session, strategy_tag)

        return await asyncio.to_thread(_read)

    async def compare_strategies(self) -> list[StrategyPerformancePayload]:
        await self._ensure_schema()

        def _read() -> list[StrategyPerformancePayload]:
            with read_only_session_scope(self._session_factory) as session:
                return journal.read_strategy_performance_ranked(session)

        return await asyncio.to_thread(_read)
