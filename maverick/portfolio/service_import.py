"""CSV import orchestration, split out of `service.py` to stay under the
package's 500-line file-size cap (`tests/structure/test_harness_rules.py`).

Same layer as `service.py`, which mixes `ImportServiceMixin` into
`PortfolioService`. `csv_import.py` reads the file; this module applies the
portfolio's own validation, combines rows of one ticker, and saves.

A save is one transaction under the lock `add_position` takes. Which tickers
are already held is decided inside it, so a second import, or two at once,
cannot add the same holding twice. The sector lookups use the network, so
they finish before the transaction starts.
"""

import asyncio
from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING

from sqlalchemy.orm import Session, sessionmaker

from maverick.market_data.service import MarketDataService
from maverick.platform.db import session_scope
from maverick.platform.telemetry import get_logger
from maverick.portfolio import service_risk
from maverick.portfolio.csv_import import (
    JOINED_CLASS_SHARES,
    LOT_DETAIL_REASON,
    Lot,
    ParsedPositions,
    collapse_skipped,
    parse_positions_csv,
)
from maverick.portfolio.data import lock_portfolio, read_positions, upsert_position
from maverick.portfolio.ledger import add_shares
from maverick.portfolio.types import (
    ImportedPosition,
    PositionImportResult,
    PositionPayload,
    SkippedRow,
)

logger = get_logger(__name__)

_SECTOR_CONCURRENCY = 4
# All lookups together. A sector is optional, so a slow provider costs the
# remaining sectors, not the import.
_SECTOR_LOOKUP_SECONDS = 30.0


class ImportServiceMixin:
    """`import_positions` for `PortfolioService`, which supplies the rest."""

    _market_data: MarketDataService
    _session_factory: sessionmaker[Session]

    if TYPE_CHECKING:

        async def _ensure_schema(self) -> None: ...

        async def _read_positions(
            self, user_id: str, portfolio_name: str
        ) -> list[PositionPayload]: ...

        @staticmethod
        def _normalize_ticker(ticker: str) -> str: ...

        def _validate_shares(self, shares: Decimal) -> None: ...

        def _validate_price(self, price: Decimal) -> None: ...

    async def import_positions(
        self, user_id: str, portfolio_name: str, csv_text: str, confirm: bool = False
    ) -> PositionImportResult:
        """Preview a broker CSV, or save it when `confirm` is true. Raises
        `ValueError` when the text has no usable list of holdings."""
        parsed = parse_positions_csv(csv_text)
        # Today, like `add_position` without a date. A position has one date, and
        # most broker files have none.
        purchase_date = date.today().isoformat()
        found, rows = self._combine_lots(parsed, purchase_date)
        warnings = parsed.warnings + self._partial_warnings(parsed, rows)

        await self._ensure_schema()
        held = _held_tickers(await self._read_positions(user_id, portfolio_name))
        warnings += [
            f"{dotted} is held as {joined}. Use {joined} to add or remove its shares."
            for joined, dotted in JOINED_CLASS_SHARES.items()
            if joined in held and dotted in {p.ticker for p in found}
        ]
        new = [p for p in found if p.ticker not in held]
        saved = False
        if confirm and new:
            sectors = await self._resolve_sectors([p.ticker for p in new])
            new = await asyncio.to_thread(
                self._write_new, user_id, portfolio_name, new, sectors
            )
            saved = bool(new)
            unknown = [p.ticker for p in new if sectors.get(p.ticker) is None]
            if unknown:
                warnings.append(
                    f"No sector was found for {', '.join(unknown)}. Adding to such a "
                    "position later looks its sector up again."
                )

        new_tickers = {p.ticker for p in new}
        already_held = [p.ticker for p in found if p.ticker not in new_tickers]
        skipped = collapse_skipped(parsed.skipped)
        return PositionImportResult(
            saved=saved,
            message=_message(saved, len(new), already_held, portfolio_name),
            portfolio_name=portfolio_name,
            purchase_date=purchase_date,
            counts={
                "lines": parsed.line_count,
                "header_lines": len(parsed.header_rows),
                "position_lines": sum(len(rows[t]) for t in new_tickers),
                "already_held_lines": sum(len(rows[t]) for t in already_held),
                "skipped_lines": sum(s.end_row - s.row + 1 for s in skipped),
                "positions": len(new),
                "already_held": len(already_held),
            },
            columns=parsed.columns,
            positions=[
                ImportedPosition(
                    ticker=p.ticker,
                    shares=p.shares,
                    average_cost_basis=p.average_cost_basis,
                    total_cost=p.total_cost,
                    rows=rows[p.ticker],
                )
                for p in new
            ],
            already_held=already_held,
            skipped=skipped,
            warnings=warnings,
        )

    def _combine_lots(
        self, parsed: ParsedPositions, purchase_date: str
    ) -> tuple[list[PositionPayload], dict[str, list[int]]]:
        """One position per ticker, sorted, and the file rows behind each.
        A lot the portfolio would reject moves to `parsed.skipped`."""

        def skip(lot: Lot, reason: ValueError) -> None:
            parsed.skipped.append(
                SkippedRow(
                    row=lot.row, end_row=lot.row, symbol=lot.symbol, reason=str(reason)
                )
            )

        lots: dict[str, list[Lot]] = {}
        for lot in parsed.lots:
            try:
                ticker = self._normalize_ticker(lot.symbol)
                self._validate_shares(lot.shares)
                self._validate_price(lot.cost_per_share)
            except ValueError as exc:
                skip(lot, exc)
            else:
                lots.setdefault(ticker, []).append(lot)

        positions, rows = [], {}
        for ticker, group in sorted(lots.items()):
            # Sum the exact values first, so rounding happens once per ticker
            # and not once per lot.
            shares = sum((lot.shares for lot in group), Decimal(0))
            cost = sum((lot.shares * lot.cost_per_share for lot in group), Decimal(0))
            try:
                self._validate_shares(shares)
                positions.append(
                    add_shares(None, ticker, shares, cost / shares, purchase_date)
                )
            except ValueError as exc:
                for lot in group:
                    skip(lot, exc)
            else:
                rows[ticker] = [lot.row for lot in group]
        return positions, rows

    def _partial_warnings(
        self, parsed: ParsedPositions, rows: dict[str, list[int]]
    ) -> list[str]:
        """Name each ticker with rows both read and skipped: its position may
        not hold every share the file lists."""
        partial: dict[str, list[int]] = {}
        for skip in parsed.skipped:
            if skip.symbol is None or skip.reason == LOT_DETAIL_REASON:
                continue
            try:
                ticker = self._normalize_ticker(
                    JOINED_CLASS_SHARES.get(skip.symbol.upper(), skip.symbol)
                )
            except ValueError:
                continue
            if ticker in rows:
                partial.setdefault(ticker, []).append(skip.row)
        return [
            f"{ticker} may be incomplete: line {', '.join(map(str, lines))} for the "
            "same ticker was skipped. See `skipped` for the reason."
            for ticker, lines in sorted(partial.items())
        ]

    async def _resolve_sectors(self, tickers: list[str]) -> dict[str, str | None]:
        """Sectors found within the time limit. A ticker may be missing."""
        semaphore = asyncio.Semaphore(_SECTOR_CONCURRENCY)
        sectors: dict[str, str | None] = {}

        async def _resolve(ticker: str) -> None:
            async with semaphore:
                sectors[ticker] = await service_risk.resolve_sector(
                    self._market_data, ticker
                )

        try:
            async with asyncio.timeout(_SECTOR_LOOKUP_SECONDS):
                await asyncio.gather(*(_resolve(ticker) for ticker in tickers))
        except TimeoutError:
            logger.warning(
                "portfolio: sector lookups for an import stopped after %s seconds",
                _SECTOR_LOOKUP_SECONDS,
            )
        return sectors

    def _write_new(
        self,
        user_id: str,
        portfolio_name: str,
        positions: list[PositionPayload],
        sectors: dict[str, str | None],
    ) -> list[PositionPayload]:
        """Save every position not held yet, or none. Returns those saved."""
        with session_scope(self._session_factory, sqlite_immediate=True) as session:
            portfolio_id = lock_portfolio(session, user_id, portfolio_name)
            held = _held_tickers(read_positions(session, portfolio_id))
            new = [p for p in positions if p.ticker not in held]
            for position in new:
                upsert_position(
                    session,
                    portfolio_id,
                    position.model_copy(
                        update={"sector": sectors.get(position.ticker)}
                    ),
                )
            return new


def _held_tickers(positions: list[PositionPayload]) -> set[str]:
    """The tickers held, plus the dotted form of a class share stored without
    its dot: `BRK.B` used to be rejected, so it may be held as `BRKB`."""
    held = {p.ticker for p in positions}
    return held | {JOINED_CLASS_SHARES[t] for t in held & JOINED_CLASS_SHARES.keys()}


def _message(
    saved: bool, count: int, already_held: list[str], portfolio_name: str
) -> str:
    noun = "position" if count == 1 else "positions"
    if saved:
        return (
            f"Saved {count} {noun} to portfolio {portfolio_name!r}, with today as "
            "the purchase date."
        )
    if count:
        return (
            f"Preview only: nothing was saved. {count} {noun} can be added to "
            f"portfolio {portfolio_name!r}. Check them and the skipped rows, then "
            "call again with the same csv_text and confirm=True to save them."
        )
    if already_held:
        return (
            f"Nothing to import: portfolio {portfolio_name!r} already holds every "
            "ticker that could be read. Held positions are never changed here."
        )
    return "Nothing to import: no row could be read as a holding. See `skipped`."
