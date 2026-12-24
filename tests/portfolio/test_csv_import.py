"""Tests for maverick.portfolio.csv_import, the pure broker CSV parser."""

import random
from decimal import Decimal

import pytest

from maverick.portfolio import csv_import
from maverick.portfolio.csv_import import (
    LOT_DETAIL_REASON,
    collapse_skipped,
    parse_positions_csv,
)
from tests.portfolio import csv_samples


def _lots(text: str) -> list[tuple[str, Decimal, Decimal]]:
    return [
        (lot.symbol, lot.shares, lot.cost_per_share)
        for lot in parse_positions_csv(text).lots
    ]


def _reasons(text: str) -> dict[int, str]:
    """Every skipped line number, with collapsed runs written out."""
    return {
        line: skip.reason
        for skip in parse_positions_csv(text).skipped
        for line in range(skip.row, skip.end_row + 1)
    }


ALL_SAMPLES = {
    "schwab": csv_samples.SCHWAB,
    "fidelity": csv_samples.fidelity(csv_samples.FIDELITY_TITLE_CASE_HEADER),
    "vanguard-cost-basis": csv_samples.VANGUARD_COST_BASIS,
    "ibkr-activity": csv_samples.IBKR_ACTIVITY,
    "ibkr-flex": csv_samples.IBKR_FLEX,
    "plain": csv_samples.PLAIN,
}


# ---------------------------------------------------------------------------
# broker formats
# ---------------------------------------------------------------------------


def test_schwab_reads_every_account_section():
    parsed = parse_positions_csv(csv_samples.SCHWAB)

    assert [(lot.row, lot.symbol, lot.shares) for lot in parsed.lots] == [
        (5, "MSFT", Decimal("12")),
        (6, "BRK/B", Decimal("5")),
        (7, "SCHB", Decimal("1000.5")),
        (16, "MSFT", Decimal("8")),
    ]
    # Schwab gives only a total cost, so the per-share cost is a division.
    assert parsed.lots[0].cost_per_share == Decimal("300")
    assert parsed.lots[2].cost_per_share == Decimal("20")
    # The two account headers name the same columns, so they are listed once.
    [columns] = parsed.columns
    assert columns.header_row == 4
    assert columns.symbol == "Symbol"
    assert columns.shares == "Qty (Quantity)"
    assert columns.cost_per_share is None
    assert columns.total_cost == "Cost Basis"


def test_schwab_skips_have_reasons():
    reasons = _reasons(csv_samples.SCHWAB)

    assert "before the column headers" in reasons[1]
    assert "Incomplete" in reasons[8] and "cost" in reasons[8]
    assert "option" in reasons[9]
    assert "bond" in reasons[10]
    assert "cash" in reasons[11]
    assert "total" in reasons[12]
    assert "blank" in reasons[13]
    assert "only one value" in reasons[14]
    assert "total" in reasons[17]


@pytest.mark.parametrize(
    "header",
    [
        csv_samples.FIDELITY_TITLE_CASE_HEADER,
        csv_samples.FIDELITY_SENTENCE_CASE_HEADER,
    ],
)
def test_fidelity(header):
    text = csv_samples.fidelity(header)

    assert _lots(text) == [
        ("AAPL", Decimal("25"), Decimal("150.00")),
        # Fidelity writes Berkshire's class shares without a separator.
        ("BRK.B", Decimal("2"), Decimal("400.00")),
        ("AAPL", Decimal("10"), Decimal("180.00")),
    ]
    reasons = _reasons(text)
    assert "cash" in reasons[2]
    assert "option" in reasons[5]
    assert "short" in reasons[6]
    assert "CUSIP" in reasons[7]
    assert "pending" in reasons[8]
    assert "n/a" in reasons[10] and "cost" in reasons[10]
    assert "blank" in reasons[11]
    assert "no ticker" in reasons[12]


def test_vanguard_holdings_have_no_cost_and_never_use_the_market_price():
    with pytest.raises(ValueError, match="no cost column") as error:
        parse_positions_csv(csv_samples.VANGUARD_HOLDINGS)

    assert "Vanguard" in str(error.value)
    assert "Cost basis" in str(error.value)


def test_vanguard_cost_basis_export_reads_each_lot():
    assert _lots(csv_samples.VANGUARD_COST_BASIS) == [
        ("VTI", Decimal("10.0000"), Decimal("200.00")),
        ("VTI", Decimal("5.0000"), Decimal("230.00")),
    ]


def test_ibkr_activity_statement_counts_a_position_once():
    text = csv_samples.IBKR_ACTIVITY

    assert _lots(text) == [
        ("AAPL", Decimal("20"), Decimal("195.8")),
        ("BRK B", Decimal("3"), Decimal("400.333333333")),
    ]
    reasons = _reasons(text)
    assert reasons[5] == reasons[6] == LOT_DETAIL_REASON
    assert "total" in reasons[8]
    assert "EUR" in reasons[9]
    assert "option" in reasons[10]
    assert '"Trades"' in reasons[12]
    assert '"Notes"' in reasons[14]


def test_ibkr_lots_are_used_when_there_is_no_summary_row():
    text = "\n".join(
        line
        for line in csv_samples.IBKR_ACTIVITY.splitlines()
        if ",Summary,Stocks,USD,AAPL" not in line
    )

    assert _lots(text)[:2] == [
        ("AAPL", Decimal("12"), Decimal("190")),
        ("AAPL", Decimal("8"), Decimal("204.5")),
    ]


def test_ibkr_flex_query():
    text = csv_samples.IBKR_FLEX

    assert _lots(text) == [("VOO", Decimal("9"), Decimal("424.2"))]
    reasons = _reasons(text)
    assert reasons[3] == LOT_DETAIL_REASON
    assert "short" in reasons[4]
    assert "option" in reasons[5]


def test_plain_price_is_the_cost_and_says_so():
    parsed = parse_positions_csv(csv_samples.PLAIN)

    assert [(lot.symbol, lot.cost_per_share) for lot in parsed.lots] == [
        ("AAPL", Decimal("100")),
        ("MSFT", Decimal("250.25")),
    ]
    [warning] = parsed.warnings
    assert "price" in warning and "paid" in warning


@pytest.mark.parametrize(
    "header",
    [
        "symbol,shares,price,market value",
        "symbol,shares,price,day change",
        "symbol,shares,price,security type",
        "symbol,qty (quantity),price,description",
        "symbol,shares,cost,notes",
    ],
)
def test_price_beside_market_columns_is_not_a_cost(header):
    with pytest.raises(ValueError, match="no cost column"):
        parse_positions_csv(f"{header}\nAAPL,10,100,1000\n")


def test_price_beside_an_exchange_column_is_a_cost():
    text = "symbol,shares,price,exchange\nAAPL,10,100,NASDAQ\n"

    assert _lots(text) == [("AAPL", Decimal("10"), Decimal("100"))]


def test_a_statement_row_is_not_read_under_another_sections_header():
    """Someone who trims the file may leave a section without its header."""
    text = "\n".join(
        line
        for line in csv_samples.IBKR_ACTIVITY.splitlines()
        if not line.startswith("Trades,Header")
    )

    assert [lot[0] for lot in _lots(text)] == ["AAPL", "BRK B"]
    assert '"Trades"' in _reasons(text)[11]


@pytest.mark.timeout(5)
def test_a_huge_symbol_cell_is_skipped_quickly_and_echoed_briefly():
    text = f"{_HEADER}\nA{' ' * 100_000}B,,,,1,2,2\nMSFT,,,,1,2,2\n"

    [skip] = parse_positions_csv(text).skipped
    assert "not a ticker" in skip.reason
    assert skip.symbol is not None and len(skip.symbol) <= 40


@pytest.mark.parametrize("sample", ALL_SAMPLES.values(), ids=ALL_SAMPLES.keys())
def test_every_line_is_a_header_a_lot_or_a_listed_skip(sample):
    parsed = parse_positions_csv(sample)

    skipped = [
        line for skip in parsed.skipped for line in range(skip.row, skip.end_row + 1)
    ]
    seen = sorted(skipped + [lot.row for lot in parsed.lots] + parsed.header_rows)
    assert seen == list(range(1, parsed.line_count + 1))
    assert all(skip.reason for skip in parsed.skipped)


# ---------------------------------------------------------------------------
# single rows
# ---------------------------------------------------------------------------

_HEADER = "Ticker,Name,Security Type,Currency,Quantity,Cost per share,Total cost"


def _one(row: str) -> tuple[str, Decimal, Decimal]:
    [lot] = _lots(f"{_HEADER}\n{row}\n")
    return lot


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        (",,,,,,", "blank"),
        ("Grand Total,,,,,,5000", "total"),
        ("Subtotal,,,,3,,5000", "total"),
        (",Account Total,,,,,5000", "total"),
        (",Some text,,,1,2,", "no ticker"),
        ("Cash & Cash Investments,,,,,,500", "cash"),
        ("CASH,,,,500,1,500", "portfolio_add_position"),
        ("USD,,,,500,1,500", "portfolio_add_position"),
        ("USD,US DOLLAR,,,500,1,500", "portfolio_add_position"),
        (",Total Bond Mkt Index Inst,,,1,2,", "no ticker"),
        ("SWVXX,,,,500,1,500", "cash"),
        ("FCASH**,,,,500,1,500", "cash"),
        ("ABCD,PRIME MONEY MARKET FUND,,,500,1,500", "cash"),
        ("AAPL,,Money Market,,500,1,500", "cash"),
        ("AAPL,,Equity and Index Options,,1,2,2", "option"),
        ("AAPL,,OPT,,1,2,2", "option"),
        ("F270115C10,,,,1,2,2", "option"),
        ("AAPL  270115C00200000,,,,1,2,2", "option"),
        ("AAPL 01/15/2027 230.00 C,,,,1,2,2", "option"),
        ("MSFT 15JAN27 400 C,,,,1,2,2", "option"),
        ("T,,Corporate Bond,,1,2,2", "bond"),
        ("T,,BILL,,1,2,2", "bond"),
        ("912797LB1,,,,1,2,2", "CUSIP"),
        ("BTC,,Cryptocurrency,,1,2,2", "Cryptocurrency"),
        ("ES,,FUT,,1,2,2", "FUT"),
        ("SAP,,,EUR,1,2,2", "EUR"),
        ("AAPL,,,,-5,100,500", "short"),
        ("AAPL,,,,(5),100,500", "short"),
        ("AAPL,,,,0,100,0", "0 shares"),
        ("AAPL,,,,,100,500", "blank"),
        ("AAPL,,,,ten,100,1000", "ten"),
        ('AAPL,,,,"1,5",100,150', "1,5"),
        ("AAPL,,,,5,,", "cost"),
        ("AAPL,,,,5,--,n/a", "--"),
        ("AAPL,,,,5,0,0", "cost"),
        ("AAPL,,,,5,-3,", "cost"),
        ("AAPL,,,,5,100,900", "disagree"),
        ("AAPL,,,,1,000,150,9", "more values"),
    ],
)
def test_skip_reasons(row, reason):
    text = f"{_HEADER}\n{row}\nMSFT,,,,1,2,2\n"

    assert _lots(text) == [("MSFT", Decimal("1"), Decimal("2"))]
    assert reason in _reasons(text)[2]


def test_a_quote_that_swallows_later_rows_is_reported():
    text = f'{_HEADER}\nMSFT,,,,1,2,2\nAAPL,"oops,,,5,100,500\nNVDA,,,,1,2,2\n'

    assert _lots(text) == [("MSFT", Decimal("1"), Decimal("2"))]
    reasons = _reasons(text)
    assert "quote" in reasons[3] and reasons[3] == reasons[4]


@pytest.mark.parametrize(
    ("cell", "expected"),
    [
        ("10", "10"),
        ("+10", "10"),
        ("1.50", "1.50"),
        (".5", "0.5"),
        ("$1.25", "1.25"),
        ("$ 1.25", "1.25"),
        ('"1,234,567.89"', "1234567.89"),
    ],
)
def test_number_formats(cell, expected):
    assert _one(f"AAPL,,,,{cell},2,")[1] == Decimal(expected)


@pytest.mark.parametrize("cell", ["1e5", "NaN", "Infinity", "0x10", "1_000", "1.2.3"])
def test_number_formats_that_are_not_read(cell):
    text = f"{_HEADER}\nAAPL,,,,{cell},2,\n"

    assert _lots(text) == []


def test_cost_per_share_is_preferred_over_a_total_that_agrees():
    # 261.165 * 239.11 = 62447.16, and the broker's total is 62448.01.
    assert _one('VTI,,,,261.165,239.11,"$62,448.01"')[2] == Decimal("239.11")


def test_a_total_alone_is_divided_by_the_shares():
    assert _one("AAPL,,,,4,--,1000.50")[2] == Decimal("250.125")


def test_a_per_share_cost_rounded_too_coarsely_uses_the_total():
    """A penny stock's cost shows as $0.01, but the total has the real cost."""
    assert _one("ABCD,,,,10000,$0.01,$51.00")[2] == Decimal("0.0051")
    assert _one("ABCD,,,,10000,$0.00,$41.00")[2] == Decimal("0.0041")


def test_fidelity_account_type_is_not_a_security_type():
    text = "Symbol,Quantity,Average Cost Basis,Type\nAAPL,1,2,Cash\nMSFT,1,2,Margin\n"

    assert [lot[0] for lot in _lots(text)] == ["AAPL", "MSFT"]


def test_a_bond_etf_is_not_a_bond():
    assert _one("BND,,Bond ETF,USD,10,70,700")[0] == "BND"


def test_a_stock_whose_ticker_is_cash_is_kept_when_it_is_named():
    assert _one("CASH,PATHWARD FINANCIAL INC,Equity,USD,10,70,700")[0] == "CASH"


def test_a_later_header_with_another_column_order_is_followed():
    text = (
        "Symbol,Quantity,Cost per share\nAAPL,1,2\n"
        "\n"
        "Cost per share,Symbol,Quantity\n30,MSFT,4\n"
    )

    assert _lots(text) == [
        ("AAPL", Decimal("1"), Decimal("2")),
        ("MSFT", Decimal("4"), Decimal("30")),
    ]


# ---------------------------------------------------------------------------
# files that cannot be used
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   \n\n",
        "not a csv",
        "/home/me/Downloads/positions.csv",
        "a,b,c\n1,2,3\n",
        "<html><body>Sign in</body></html>",
        '{"symbol": "AAPL"}',
    ],
)
def test_unusable_text_says_what_is_needed(text):
    with pytest.raises(ValueError, match="column headers"):
        parse_positions_csv(text)


def test_a_transaction_history_is_refused():
    text = (
        '"Date","Action","Symbol","Description","Quantity","Price","Fees & Comm",'
        '"Amount"\n"12/01/2026","Buy","AAPL","APPLE","10","$100","","-$1000"\n'
    )

    with pytest.raises(ValueError, match="transaction history"):
        parse_positions_csv(text)


def test_holdings_without_tickers_are_not_called_a_transaction_history():
    """An older Vanguard download: funds by name, then the transactions."""
    text = (
        "Fund Account Number,Fund Name,Price,Shares,Total Value,\n"
        "1-2,Invented Index Fund,10.00,3,30.00,\n\n"
        "Account Number,Trade Date,Process Date,Transaction Type,Shares,\n"
        "1-2,12/01/2026,12/01/2026,Buy,3,\n"
    )

    with pytest.raises(ValueError, match="no ticker column"):
        parse_positions_csv(text)


def test_input_size_is_capped():
    with pytest.raises(ValueError, match="too large"):
        parse_positions_csv("x" * (csv_import.MAX_CHARS + 1))


def test_line_count_is_capped():
    rows = "AAPL,1,2\n" * csv_import.MAX_LINES

    with pytest.raises(ValueError, match="too many lines"):
        parse_positions_csv(f"symbol,shares,cost per share\n{rows}")


def test_an_oversized_cell_is_skipped_not_a_crash():
    parsed = parse_positions_csv(
        f'symbol,shares,price\n"{"x" * 200_000}",1,2\nMSFT,1,2\n'
    )

    assert [lot.symbol for lot in parsed.lots] == ["MSFT"]
    assert "oversized value" in parsed.skipped[0].reason


def test_random_garbage_never_raises_anything_but_value_error():
    rng = random.Random(7)
    alphabet = 'AB,,,"\n\r\t 01.$()-*\x00\ufeffé'
    for _ in range(500):
        body = "".join(rng.choice(alphabet) for _ in range(rng.randrange(200)))
        for text in (
            body,
            f"{_HEADER}\n{body}",
            f"{csv_samples.IBKR_ACTIVITY}Open Positions,Header,Symbol,Quantity,"
            f"Cost Price\n{body}\nOpen Positions\nOpen Positions,{body}",
        ):
            try:
                parsed = parse_positions_csv(text)
            except ValueError:
                continue
            assert all(lot.shares > 0 and lot.cost_per_share > 0 for lot in parsed.lots)


def test_collapse_skipped_joins_only_identical_neighbours():
    text = f"{_HEADER}\n,,,,,,\n,,,,,,\nAAPL,,,,0,1,\nMSFT,,,,0,1,\n,,,,,,\n"

    rows = [
        (skip.row, skip.end_row, skip.symbol)
        for skip in collapse_skipped(parse_positions_csv(text).skipped)
    ]

    assert rows == [(2, 3, None), (4, 4, "AAPL"), (5, 5, "MSFT"), (6, 6, None)]


@pytest.mark.parametrize(
    "column", ["AssetClass", "Asset Category", "ClientAccountID", "Account ID"]
)
def test_a_price_beside_any_broker_column_is_not_a_cost(column):
    with pytest.raises(ValueError, match="no cost column"):
        parse_positions_csv(f"Symbol,Shares,Price,{column}\nAAPL,10,200,STK\n")


def test_a_row_with_broken_quotes_is_skipped_and_the_rest_is_read():
    parsed = parse_positions_csv(
        'symbol,shares,cost per share\nAAPL,10,"100"0\nMSFT,1,400\n"NVDA,2,5\n'
    )

    assert [lot.symbol for lot in parsed.lots] == ["MSFT"]
    assert [(s.row, s.end_row) for s in parsed.skipped] == [(2, 2), (4, 4)]
    assert all("broken quotes" in s.reason for s in parsed.skipped)


@pytest.mark.parametrize(
    ("total", "cost"), [("51", Decimal("0.0051")), ("149", Decimal("0.0149"))]
)
def test_a_total_that_rounds_to_the_printed_cost_is_used(total, cost):
    parsed = parse_positions_csv(
        f"symbol,shares,cost per share,total cost\nPENY,10000,0.01,{total}\n"
    )

    assert [lot.cost_per_share for lot in parsed.lots] == [cost]


@pytest.mark.parametrize("total", ["200", "160", "40"])
def test_a_total_that_cannot_round_to_the_printed_cost_is_skipped(total):
    parsed = parse_positions_csv(
        f"symbol,shares,cost per share,total cost\nPENY,10000,0.01,{total}\n"
    )

    assert parsed.lots == []
    assert "disagree" in parsed.skipped[0].reason
