"""Recognize the header rows of a broker's holdings CSV. Pure; imports types.

`csv_import.py` reads each row of the file against the `Section` built here
from the nearest header above it. The names below come from public
descriptions of the broker files, listed in `docs/features/portfolio.md`.
"""

import re
from dataclasses import dataclass

from maverick.portfolio.types import DetectedColumns

# Header names are compared as lowercase letters and digits only, so
# "Cost Basis Total", "Cost basis total" and "CostBasisTotal" are the same.
_COLUMNS = {
    "symbol": {"symbol", "ticker", "tickersymbol", "stocksymbol", "symbolcusip"},
    "shares": {"shares", "quantity", "qty", "qtyquantity", "numberofshares"},
    "cost_per_share": {
        "averagecostbasis",  # Fidelity
        "costpershare",  # Vanguard cost basis export
        "costprice",  # Interactive Brokers activity statement
        "costbasisprice",  # Interactive Brokers Flex Query
        "costshare",
        "costbasispershare",
        "averagecost",
        "averagecostpershare",
        "avgcost",
        "averageprice",
        "avgprice",
        "purchaseprice",
        "buyprice",
        "pricepaid",
        "unitcost",
    },
    "total_cost": {
        "costbasis",  # Schwab, Interactive Brokers activity statement
        "costbasistotal",  # Fidelity
        "costbasismoney",  # Interactive Brokers Flex Query
        "totalcost",  # Vanguard cost basis export
        "totalcostbasis",
    },
    "security_type": {"securitytype", "assettype", "assetcategory", "assetclass"},
    "type": {"type"},
    "currency": {"currency", "currencyprimary"},
    "detail": {"datadiscriminator", "levelofdetail"},
    "side": {"side"},
    "account": {"clientaccountid", "accountid", "accountnumber"},
    "description": {"description", "investmentname", "name", "companyname"},
}
_TRANSACTION_COLUMNS = {
    "tradedate",
    "settlementdate",
    "processdate",
    "rundate",
    "transactiontype",
    "transactiondescription",
    "action",
    "buysell",
    "tprice",
    "tradeprice",
    "proceeds",
}
_OTHER_COLUMNS = {
    "price",
    "shareprice",
    "lastprice",
    "marketvalue",
    "currentvalue",
    "totalvalue",
    "fundaccountnumber",
    "accountname",
    "fundname",
    "plannumber",
    "planname",
}
_HEADER_WORDS = set().union(*_COLUMNS.values(), _TRANSACTION_COLUMNS, _OTHER_COLUMNS)
# A plain "price" column is what the person paid only in a file they wrote
# themselves. Beside any of these names it is a broker's market price.
_MARKET_COLUMN = re.compile(
    r"value|mkt|market|(?<!ex)change|chng|gain|loss|today|day|last|current|unrealized"
    r"|yield|accountn|investmentname|securitytype|assettype|qtyquantity"
)

_NO_HOLDINGS = (
    "No list of holdings was found in this text. Pass the contents of a "
    "comma-separated (CSV) file, not its path. It must have a row of column "
    "headers with a ticker (Symbol), a share count (Quantity or Shares), and "
    "what you paid (Cost per share, or Total cost)."
)
_NO_COST = (
    "This file has no cost column that can be used, so nothing can be imported. "
    "A market price is not what you paid, and a column named only 'Cost' could "
    "be per share or a total. Add a 'Cost per share' or 'Total cost' column. "
    "Vanguard's holdings download has no cost at all: export the unrealized "
    "gains from its Cost basis page instead."
)
_NO_TICKER = (
    "This file lists holdings but has no ticker column, so nothing can be "
    "imported. Add a 'Symbol' column, and a 'Cost per share' or 'Total cost' "
    "column if there is none."
)
_TRANSACTIONS = (
    "This is a transaction history, not a list of holdings. Export the "
    "positions (holdings) page instead."
)


@dataclass(frozen=True)
class Section:
    """A header row and what its columns are. `problem` says why no row under
    it can be imported; `error` is the advice when the whole file is like that.
    `statement_name` is set for an Interactive Brokers statement section."""

    header_row: int
    header: list[str]
    columns: dict[str, int]
    statement_name: str | None = None
    problem: str | None = None
    error: str | None = None
    price_is_cost: bool = False

    def cell(self, role: str, cells: list[str]) -> str:
        """The row's value for `role`, or "" when the column is absent."""
        index = self.columns.get(role)
        return cells[index] if index is not None and index < len(cells) else ""


def _squash(cell: str) -> str:
    return re.sub(r"[^a-z0-9]", "", cell.lower())


def is_header(cells: list[str]) -> bool:
    """Whether this row names columns, including ones that cannot be imported
    (a transaction history), so their rows are not read under an older header."""
    names = {_squash(cell) for cell in cells}
    if names & _COLUMNS["symbol"] and names & _COLUMNS["shares"]:
        return True
    return len(names & _HEADER_WORDS) >= 3


def read_section(row: int, cells: list[str], statement_name: str | None) -> Section:
    """Map a header row's columns, and decide whether its rows are holdings."""
    names = [_squash(cell) for cell in cells]
    columns: dict[str, int] = {}
    for role, aliases in _COLUMNS.items():
        index = next((i for i, name in enumerate(names) if name in aliases), None)
        if index is not None:
            columns[role] = index

    problem = error = None
    price_is_cost = False
    if statement_name not in (None, "Open Positions"):
        problem = (
            f'in the "{statement_name[:80]}" section, which is not a list of holdings'
        )
    elif _TRANSACTION_COLUMNS & set(names):
        problem, error = "transaction history, not a holding", _TRANSACTIONS
    elif "symbol" not in columns:
        problem = "in a section without a ticker column"
        error = _NO_TICKER if "shares" in columns else None
    elif "shares" not in columns:
        problem = "in a section without a share count column"
    elif not columns.keys() & {"cost_per_share", "total_cost"}:
        if "price" in names and not any(map(_MARKET_COLUMN.search, names)):
            columns["cost_per_share"] = names.index("price")
            price_is_cost = True
        else:
            problem = "in a section without a cost column; a market price is not a cost"
            error = _NO_COST
    return Section(row, cells, columns, statement_name, problem, error, price_is_cost)


def detected_columns(sections: list[Section]) -> list[DetectedColumns]:
    """The column names in use, listing headers that name the same ones once."""
    found: list[DetectedColumns] = []
    for section in sections:
        names = {
            role: section.cell(role, section.header) or None
            for role in ("symbol", "shares", "cost_per_share", "total_cost")
        }
        if all(names != seen.model_dump(exclude={"header_row"}) for seen in found):
            found.append(
                DetectedColumns.model_validate(
                    {"header_row": section.header_row, **names}
                )
            )
    return found


def explain_unusable(sections: list[Section]) -> str:
    """What to tell the person when no section has importable holdings."""
    errors = {section.error for section in sections}
    for error in (_NO_COST, _NO_TICKER, _TRANSACTIONS):
        if error in errors:
            return error
    return _NO_HOLDINGS
