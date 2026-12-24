"""Read a broker's CSV export of holdings. Third layer (sibling of ledger):
pure text in, `Decimal` lots out, with no database and no network.

A broker file is a list of rows with one or more header rows somewhere in it,
so each row is read against the nearest header above it. Two rules hold
throughout:

* No line is dropped silently. Every line is a header, a lot, or a
  `SkippedRow` with a reason.
* Nothing is guessed. A market price is never used as a cost, and a row whose
  share count or cost cannot be read exactly is skipped.

Header rows are recognized in `csv_columns.py`.
"""

import csv
import io
import re
from dataclasses import dataclass, field
from decimal import Decimal

from maverick.portfolio.csv_columns import (
    Section,
    detected_columns,
    explain_unusable,
    is_header,
    read_section,
)
from maverick.portfolio.types import DetectedColumns, SkippedRow

MAX_CHARS = 1_000_000
MAX_LINES = 5_000
# Longer than any real ticker or amount. Also bounds the patterns below.
_MAX_CELL_CHARS = 40

LOT_DETAIL_REASON = "tax lot detail, already counted in the position's summary row"

_NUMBER = re.compile(r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)?(?:\.[0-9]*)?")
_TOTAL = re.compile(
    r"(?:(?:account|positions|portfolio|grand|sub)[ -]?)?totals?\b", re.I
)
_OPTION_SYMBOL = re.compile(
    r"-?[A-Z.]{1,6}[0-9]?\s*[0-9]{6}[CP][0-9.]+"  # AAPL270115C200, OCC style
    r"|[A-Z./]+\s+[0-9]{1,2}/[0-9]{1,2}/[0-9]{2,4}\s.*[CP]"  # AAPL 01/15/2027 230 C
    r"|[A-Z. ]+\s+[0-9]{1,2}[A-Z]{3}[0-9]{2}\s.*[CP]"  # MSFT 15JAN27 400 C
)
_CUSIP = re.compile(r"[0-9A-Z]{8}[0-9]")
_MONEY_FUND_SYMBOL = re.compile(r".+\*\*|[A-Z]{3}XX")
_MONEY_FUND_NAME = re.compile(r"money market|cash reserves", re.I)
_CASH_NAME = re.compile(r"cash|dollar|euro|pound|yen|franc|currency", re.I)
_CASH_SYMBOLS = {"CASH", "USD", "EUR", "GBP", "CAD", "JPY", "CHF", "AUD", "HKD"}
# Fidelity prints these without the separator. Others look like any other
# ticker, so only the ones known to be class shares are converted.
JOINED_CLASS_SHARES = {
    "BRKA": "BRK.A",
    "BRKB": "BRK.B",
    "BFA": "BF.A",
    "BFB": "BF.B",
}

_AGREES_WITHIN = Decimal("0.01")


@dataclass(frozen=True)
class Lot:
    """One importable row. `symbol` is not yet checked by the portfolio."""

    row: int
    symbol: str
    shares: Decimal
    cost_per_share: Decimal


@dataclass
class ParsedPositions:
    lots: list[Lot] = field(default_factory=list)
    skipped: list[SkippedRow] = field(default_factory=list)
    columns: list[DetectedColumns] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    header_rows: list[int] = field(default_factory=list)
    line_count: int = 0


class _Skip(Exception):
    """A row that cannot be imported, and why."""


# (line, trimmed cells, the header it falls under)
_HoldingRow = tuple[int, list[str], Section]
# (header line, account, symbol, currency)
_HoldingKey = tuple[int, str, str, str]


def _shown(cell: str) -> str:
    return f'"{cell[:_MAX_CELL_CHARS]}"' if cell else "blank"


def _read_rows(text: str) -> list[tuple[int, int, list[str] | None]]:
    """Every CSV record as (first line, last line, trimmed cells). The cells are
    None when its quotes are broken: read loosely, `"100"0` would be 1000."""
    if len(text) > MAX_CHARS:
        raise ValueError(
            f"The CSV text is too large ({len(text):,} characters; the limit is "
            f"{MAX_CHARS:,}). Export only the positions, or split the file."
        )
    text = text.removeprefix("\ufeff").removeprefix("ï»¿")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    rows: list[tuple[int, int, list[str] | None]] = []
    end = 0
    while True:
        try:
            cells = [cell.replace("\xa0", " ").strip() for cell in next(reader)]
        except StopIteration:
            return rows
        except csv.Error:
            cells = None
        start, end = end + 1, reader.line_num
        if end > MAX_LINES:
            raise ValueError(
                f"The CSV has too many lines (the limit is {MAX_LINES:,}). "
                "Export only the positions, or split the file."
            )
        rows.append((start, end, cells))


def _number(cell: str) -> Decimal | None:
    """The exact value of a broker's number, or None if it is not a number."""
    text = cell.replace("$", "").replace(" ", "").replace("\u2212", "-")
    negative = text.startswith("(") and text.endswith(")")
    if negative:
        text = text[1:-1]
    if (
        len(text) > _MAX_CELL_CHARS
        or not re.search(r"[0-9]", text)
        or not _NUMBER.fullmatch(text)
    ):
        return None
    value = Decimal(text.replace(",", ""))
    return -value if negative else value


def _check_security_type(kind: str, column: str) -> None:
    """Skip a security type the portfolio cannot hold. `column` is "type" for
    a bare "Type" header, which at Fidelity is the account type (Cash or
    Margin) and says nothing about the security."""
    text = kind.lower()
    if "option" in text or text in {"opt", "fop", "iopt", "fsopt", "fsfop"}:
        raise _Skip("option contract; only stocks, ETFs and funds are imported")
    if column == "type" and text == "cash":
        return
    if "cash" in text or "money market" in text:
        raise _Skip("cash or a money market fund")
    if re.search(r"\b(?:etfs?|funds?|stocks?|equity|equities)\b", text):
        return
    if re.search(r"bond|fixed income|treasur|\bbills?\b|\bnotes?\b|\bcds?\b", text):
        raise _Skip("bond or other fixed income")
    if re.search(
        r"future|forex|crypto|warrant|\bcfds?\b|^(?:fut|war|ind|cmdty)$", text
    ):
        raise _Skip(
            f"security type {_shown(kind)}; only stocks, ETFs and funds are imported"
        )


def _check_symbol(symbol: str, description: str) -> None:
    """Skip a symbol that is not a stock, ETF or fund ticker."""
    if len(symbol) > _MAX_CELL_CHARS:
        raise _Skip("not a ticker symbol")
    if _OPTION_SYMBOL.fullmatch(symbol):
        raise _Skip("option contract; only stocks, ETFs and funds are imported")
    if (
        symbol.startswith("CASH ")
        or _MONEY_FUND_SYMBOL.fullmatch(symbol)
        or _MONEY_FUND_NAME.search(description)
    ):
        raise _Skip("cash or a money market fund")
    if symbol in _CASH_SYMBOLS and (not description or _CASH_NAME.search(description)):
        raise _Skip(
            f"{symbol} looks like a cash balance; if you hold a security with that "
            "ticker, add it with portfolio_add_position"
        )
    if _CUSIP.fullmatch(symbol):
        raise _Skip("a CUSIP, not a ticker (a bond, CD or similar)")


def _cost_per_share(shares: Decimal, unit_cell: str, total_cell: str) -> Decimal:
    """The per-share cost, checked against the total when the row has both."""
    unit, total = _number(unit_cell), _number(total_cell)
    not_positive = _Skip(
        f"the cost is not above 0 ({_shown(unit_cell)} per share, "
        f"{_shown(total_cell)} in total)"
    )
    if total is None:
        if unit is None:
            raise _Skip(f"no usable cost ({_shown(unit_cell or total_cell)})")
        if unit <= 0:
            raise not_positive
        return unit
    if total <= 0 or (unit is not None and unit < 0):
        raise not_positive
    if unit is None:
        return total / shares
    gap = abs(shares * unit - total)
    if gap <= total * _AGREES_WITHIN:
        return unit
    # Brokers print a per-share cost to the cent, which is too coarse for a
    # penny stock. When rounding explains the gap, the total is the real cost.
    decimals = len(unit_cell.partition(".")[2])
    if gap <= shares * Decimal(1).scaleb(-decimals) / 2:
        return total / shares
    raise _Skip(
        f"the cost per share ({_shown(unit_cell)}) and the total cost "
        f"({_shown(total_cell)}) disagree for {shares:f} shares"
    )


def _holding_key(cells: list[str], section: Section) -> _HoldingKey:
    """What makes a row's position its own: one file can list a ticker in
    several accounts, and a summary covers only the lots of its account."""
    account, symbol, currency = (
        section.cell(role, cells).upper() for role in ("account", "symbol", "currency")
    )
    return section.header_row, account, symbol, currency


def _is_tax_lot(cells: list[str], section: Section) -> bool:
    return section.cell("detail", cells).lower() == "lot"


def _read_lot(
    row: int, cells: list[str], section: Section, summaries: set[_HoldingKey]
) -> Lot:
    """Turn a row under a usable header into a `Lot`, or raise `_Skip`."""
    symbol = section.cell("symbol", cells).upper()
    if not symbol:
        if any(map(_TOTAL.fullmatch, cells)):
            raise _Skip("total row")
        raise _Skip("no ticker symbol (a note, a disclaimer or an unlisted holding)")
    if _TOTAL.match(symbol):
        raise _Skip("total row")
    if symbol == "PENDING ACTIVITY":
        raise _Skip("pending activity, not a holding")
    if sum(map(bool, cells)) == 1:
        raise _Skip("only one value in the row (a label, not a holding)")
    for column in ("security_type", "type"):
        _check_security_type(section.cell(column, cells), column)
    _check_symbol(symbol, section.cell("description", cells))
    if _is_tax_lot(cells, section) and _holding_key(cells, section) in summaries:
        raise _Skip(LOT_DETAIL_REASON)
    currency = section.cell("currency", cells).upper()
    if currency not in ("", "USD"):
        raise _Skip(f"priced in {currency[:10]}; portfolio costs are in US dollars")
    if any(cells[len(section.header) :]):
        raise _Skip(
            "more values than column headers; a number may have a comma without quotes"
        )

    shares_cell = section.cell("shares", cells)
    shares = _number(shares_cell)
    if shares is None:
        raise _Skip(f"no readable share count ({_shown(shares_cell)})")
    if shares < 0 or section.cell("side", cells).lower() == "short":
        raise _Skip("short position (or a sale); only long holdings are imported")
    if shares == 0:
        raise _Skip("0 shares")
    cost = _cost_per_share(
        shares,
        section.cell("cost_per_share", cells),
        section.cell("total_cost", cells),
    )
    return Lot(row, JOINED_CLASS_SHARES.get(symbol, symbol), shares, cost)


def _why_not_holding(cells: list[str], section: Section | None) -> str | None:
    """Why a row that is not a header is outside any list of holdings."""
    if section is None:
        return "text before the column headers"
    name = section.statement_name
    if name is not None and cells[0] != name:
        return f"in the {_shown(cells[0])} section, which has no column headers"
    if section.problem is None and name is not None and cells[1:2] != ["Data"]:
        return "total row"
    return section.problem


def parse_positions_csv(text: str) -> ParsedPositions:
    """Parse a broker's positions export. Raises `ValueError`, with what to do
    about it, when the text has no list of holdings that states a cost."""
    result = ParsedPositions()
    sections: list[Section] = []
    holdings: list[_HoldingRow] = []

    def skip(row: int, end_row: int, reason: str, symbol: str = "") -> None:
        result.skipped.append(
            SkippedRow(
                row=row,
                end_row=end_row,
                symbol=symbol[:_MAX_CELL_CHARS] or None,
                reason=reason,
            )
        )

    for row, end_row, cells in _read_rows(text):
        result.line_count = end_row
        if cells is None:
            skip(
                row,
                end_row,
                "broken quotes or an oversized value; any holding here was not read",
            )
            continue
        # Interactive Brokers statements start each row with its section's
        # name and then "Header", "Data", "SubTotal" or "Total".
        is_statement_header = len(cells) > 2 and cells[1] == "Header"
        if not any(cells):
            skip(row, end_row, "blank row")
        elif any("\n" in cell or "\r" in cell for cell in cells):
            skip(
                row,
                end_row,
                "quoted text that runs over several lines; any holding inside it "
                "was not read",
            )
        elif is_statement_header or is_header(cells):
            name = cells[0] if is_statement_header else None
            sections.append(read_section(row, cells, name))
            result.header_rows.append(row)
        else:
            section = sections[-1] if sections else None
            reason = _why_not_holding(cells, section)
            if reason is not None:
                skip(row, end_row, reason)
            elif section is not None:
                holdings.append((row, cells, section))

    usable = [section for section in sections if section.problem is None]
    if not usable:
        raise ValueError(explain_unusable(sections))

    # Tax lots are read last: they repeat the shares of a summary row, but only
    # one that was itself read.
    summaries: set[_HoldingKey] = set()
    for row, cells, section in sorted(
        holdings, key=lambda holding: _is_tax_lot(holding[1], holding[2])
    ):
        try:
            result.lots.append(_read_lot(row, cells, section, summaries))
        except _Skip as exc:
            skip(row, row, str(exc), section.cell("symbol", cells))
        else:
            if section.cell("detail", cells).lower() == "summary":
                summaries.add(_holding_key(cells, section))
    result.lots.sort(key=lambda lot: lot.row)
    result.skipped.sort(key=lambda item: item.row)
    result.columns = detected_columns(usable)
    if any(section.price_is_cost for section in usable):
        result.warnings.append(
            "The 'price' column was read as what you paid per share. If it is the "
            "current market price, do not confirm this import."
        )
    return result


def collapse_skipped(skipped: list[SkippedRow]) -> list[SkippedRow]:
    """Join neighbouring rows that have no symbol and the same reason, so a
    long run (a transaction history, blank lines) is one entry."""
    joined: list[SkippedRow] = []
    for item in sorted(skipped, key=lambda entry: entry.row):
        last = joined[-1] if joined else None
        if (
            last is not None
            and last.symbol is None
            and item.symbol is None
            and last.reason == item.reason
            and last.end_row + 1 == item.row
        ):
            joined[-1] = last.model_copy(update={"end_row": item.end_row})
        else:
            joined.append(item)
    return joined
