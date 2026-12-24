"""Tests for `PortfolioService.import_positions` (service_import.py)."""

import asyncio
from datetime import UTC, date, datetime
from decimal import Decimal
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import event, func, select

from maverick.platform.config import DatabaseSettings
from maverick.platform.db import create_engine_from_settings
from maverick.portfolio import service_import
from maverick.portfolio.data import PF_PORTFOLIOS, PF_POSITIONS
from maverick.portfolio.service import PortfolioService
from maverick.portfolio.types import PositionImportResult
from tests.portfolio import csv_samples

COST_HEADER = "symbol,shares,cost per share"


@pytest.fixture
def lookup_sector(monkeypatch):
    lookup = AsyncMock(return_value="Technology")
    monkeypatch.setattr(service_import.service_risk, "resolve_sector", lookup)
    return lookup


@pytest.fixture
def service(tmp_path, lookup_sector):
    engine = create_engine_from_settings(
        DatabaseSettings(url=f"sqlite:///{tmp_path}/import.db")
    )
    yield PortfolioService(engine, AsyncMock())
    engine.dispose()


async def _import(
    service: PortfolioService, text: str, confirm: bool = True, name: str = "p"
) -> PositionImportResult:
    return await service.import_positions("u", name, text, confirm)


async def _stored(service: PortfolioService, name: str = "p"):
    return {
        p.ticker: (p.shares, p.average_cost_basis, p.total_cost)
        for p in await service._read_positions("u", name)
    }


def _row_counts(service: PortfolioService) -> tuple[int, int]:
    with service._engine.connect() as connection:
        portfolios, positions = (
            connection.execute(select(func.count()).select_from(table)).scalar_one()
            for table in (PF_PORTFOLIOS, PF_POSITIONS)
        )
    return portfolios, positions


# ---------------------------------------------------------------------------
# preview and save
# ---------------------------------------------------------------------------


async def test_preview_writes_nothing_and_uses_no_network(service, lookup_sector):
    await service._ensure_schema()
    statements = []
    event.listen(
        service._engine,
        "before_cursor_execute",
        lambda _conn, _cursor, sql, *_: statements.append(sql.split()[0].upper()),
    )

    result = await _import(service, csv_samples.SCHWAB, confirm=False)

    assert result.saved is False
    assert "confirm=True" in result.message
    assert [p.ticker for p in result.positions] == ["BRK.B", "MSFT", "SCHB"]
    assert set(statements) <= {"SELECT", "PRAGMA"}
    assert _row_counts(service) == (0, 0)
    lookup_sector.assert_not_awaited()


async def test_confirm_saves_exactly_what_the_preview_showed(service, lookup_sector):
    preview = await _import(service, csv_samples.SCHWAB, confirm=False)
    result = await _import(service, csv_samples.SCHWAB)

    assert result.saved is True
    assert result.positions == preview.positions
    assert await _stored(service) == {
        "BRK.B": (Decimal("5"), Decimal("350"), Decimal("1750")),
        # 12 shares for 3,600 in one account and 8 for 1,000 in the other.
        "MSFT": (Decimal("20"), Decimal("230"), Decimal("4600")),
        "SCHB": (Decimal("1000.5"), Decimal("20"), Decimal("20010")),
    }
    msft = next(p for p in result.positions if p.ticker == "MSFT")
    assert msft.rows == [5, 16]
    assert sorted(call.args[1] for call in lookup_sector.await_args_list) == [
        "BRK.B",
        "MSFT",
        "SCHB",
    ]


async def test_counts_account_for_every_line(service):
    await service.add_position("u", "p", "MSFT", Decimal("1"), Decimal("1"))

    result = await _import(service, csv_samples.SCHWAB, confirm=False)

    assert result.counts == {
        "lines": 17,
        "header_lines": 2,
        "position_lines": 2,
        "already_held_lines": 2,
        "skipped_lines": 11,
        "positions": 2,
        "already_held": 1,
    }


async def test_second_import_changes_nothing(service, lookup_sector):
    await _import(service, csv_samples.SCHWAB)
    before = await service._read_positions("u", "p")
    lookup_sector.reset_mock()

    again = await _import(service, csv_samples.SCHWAB)

    assert again.saved is False
    assert again.positions == []
    assert again.already_held == ["BRK.B", "MSFT", "SCHB"]
    assert "Nothing" in again.message
    assert await service._read_positions("u", "p") == before
    lookup_sector.assert_not_awaited()


async def test_held_tickers_are_left_alone_and_new_ones_are_added(service):
    await service.add_position("u", "p", "MSFT", Decimal("1"), Decimal("10"))

    result = await _import(service, csv_samples.SCHWAB)

    assert result.already_held == ["MSFT"]
    assert [p.ticker for p in result.positions] == ["BRK.B", "SCHB"]
    assert (await _stored(service))["MSFT"] == (
        Decimal("1"),
        Decimal("10"),
        Decimal("10"),
    )


@pytest.mark.parametrize("preview_first", [True, False])
async def test_a_class_share_held_without_its_dot_is_not_added_twice(
    service, preview_first
):
    """`BRK.B` used to be rejected, so a portfolio may hold it as `BRKB`."""
    await service.add_position("u", "p", "BRKB", Decimal(5), Decimal(300), None)
    text = f"{COST_HEADER}\nBRK.B,5,300\nMSFT,1,400\n"

    if preview_first:
        preview = await _import(service, text, confirm=False)
        assert preview.already_held == ["BRK.B"]
    result = await _import(service, text)

    assert result.already_held == ["BRK.B"]
    assert set(await _stored(service)) == {"BRKB", "MSFT"}


async def test_the_write_check_also_knows_a_class_share_without_its_dot(service):
    await service.add_position("u", "p", "BRKB", Decimal(5), Decimal(300), None)
    preview = await _import(service, f"{COST_HEADER}\nBRK.B,5,300\n", False, "other")
    assert [p.ticker for p in preview.positions] == ["BRK.B"]
    found, _ = service._combine_lots(
        service_import.parse_positions_csv(f"{COST_HEADER}\nBRK.B,5,300\n"),
        "2026-12-24",
    )

    assert service._write_new("u", "p", found, {}) == []


async def test_portfolios_are_separate(service):
    await _import(service, csv_samples.PLAIN, name="one")

    result = await _import(service, csv_samples.PLAIN, name="two")

    assert result.already_held == []
    assert await _stored(service, "one") == await _stored(service, "two")


async def test_purchase_date_is_the_import_date(service):
    result = await _import(service, csv_samples.VANGUARD_COST_BASIS)

    [position] = await service._read_positions("u", "p")
    assert result.purchase_date == date.today().isoformat()
    assert datetime.fromisoformat(position.purchase_date) == datetime.combine(
        date.today(), datetime.min.time(), UTC
    )


# ---------------------------------------------------------------------------
# arithmetic
# ---------------------------------------------------------------------------


async def test_tax_lots_combine_into_the_weighted_average(service):
    result = await _import(service, csv_samples.VANGUARD_COST_BASIS)

    [position] = result.positions
    assert position.shares == Decimal("15")
    assert position.average_cost_basis == Decimal("210")
    assert position.total_cost == Decimal("3150")
    assert position.rows == [2, 3]


async def test_a_divided_total_is_stored_to_the_cent(service):
    """1,000 / 3 does not end, but the stored total must still be 1,000."""
    await _import(service, "symbol,shares,total cost\nAAPL,3,1000\n")

    assert (await _stored(service))["AAPL"] == (
        Decimal("3"),
        Decimal("333.3333"),
        Decimal("1000"),
    )


async def test_values_that_floats_cannot_hold_are_exact(service):
    rows = "".join("AAPL,0.1,0.1\n" for _ in range(3))

    await _import(service, f"{COST_HEADER}\n{rows}")

    # As floats, 0.1 + 0.1 + 0.1 is 0.30000000000000004.
    assert (await _stored(service))["AAPL"] == (
        Decimal("0.3"),
        Decimal("0.1"),
        Decimal("0.03"),
    )


async def test_a_total_longer_than_a_float_is_exact(service):
    """18 digits: a float in the path would change the last of them. Checked
    on the preview, because SQLite itself stores floats."""
    text = f"{COST_HEADER}\nAAPL,123456789.12345678,98765.4321\n"

    [position] = (await _import(service, text, confirm=False)).positions

    assert position.total_cost == Decimal("12193263123456.7891")
    assert position.shares == Decimal("123456789.12345678")
    assert position.average_cost_basis == Decimal("98765.4321")


async def test_many_small_lots_do_not_add_up_rounding_errors(service):
    """Rounding each lot's 0.00004 cost to 4 places first would store 0."""
    rows = "".join("ABCD,0.004,0.01\n" for _ in range(100))

    await _import(service, f"{COST_HEADER}\n{rows}")

    assert (await _stored(service))["ABCD"] == (
        Decimal("0.4"),
        Decimal("0.01"),
        Decimal("0.004"),
    )


async def test_no_float_reaches_the_ledger(service, monkeypatch):
    seen = []
    original = service_import.add_shares

    def spy(position, ticker, shares, price, *args, **kwargs):
        seen.append((type(shares), type(price)))
        return original(position, ticker, shares, price, *args, **kwargs)

    monkeypatch.setattr(service_import, "add_shares", spy)
    await _import(service, csv_samples.SCHWAB)

    assert seen == [(Decimal, Decimal)] * 3


# ---------------------------------------------------------------------------
# rows the portfolio's own validation rejects
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        ("BAC PRL,1,2", "Invalid ticker"),
        ("TOOLONGNAME,1,2", "too long"),
        ("VOD.L,1,2", "Invalid ticker"),
        ("AAPL,2000000000,2", "too large"),
        ("AAPL,1,2000000", "too large"),
        ("AAPL,0.000000001,2", "too small"),
    ],
)
async def test_service_level_skips(service, row, reason):
    result = await _import(service, f"{COST_HEADER}\n{row}\nMSFT,1,2\n")

    assert list(await _stored(service)) == ["MSFT"]
    [skip] = result.skipped
    assert (skip.row, skip.end_row) == (2, 2)
    assert skip.symbol == row.split(",")[0]
    assert reason in skip.reason


async def test_class_share_spellings_are_one_position(service):
    rows = "".join(f"{s},1,100\n" for s in ("BRK.B", "BRK/B", "BRK B", "BRK-B", "BRKB"))

    await _import(service, f"{COST_HEADER}\n{rows}")

    assert await _stored(service) == {
        "BRK.B": (Decimal("5"), Decimal("100"), Decimal("500"))
    }


async def test_a_partly_skipped_ticker_is_flagged(service):
    text = f"{COST_HEADER}\nAAPL,10,100\nAAPL,5,--\nMSFT,1,2\n"

    result = await _import(service, text, confirm=False)

    [warning] = result.warnings
    assert "AAPL" in warning and "MSFT" not in warning


async def test_a_partly_skipped_class_share_without_its_dot_is_flagged(service):
    result = await _import(service, f"{COST_HEADER}\nBRKB,10,400\nBRKB,5,--\n")

    assert [p.ticker for p in result.positions] == ["BRK.B"]
    assert len(result.warnings) == 1
    assert "BRK.B may be incomplete: line 3" in result.warnings[0]


@pytest.mark.parametrize("account", ["ClientAccountID", "Account Number", "AccountId"])
async def test_a_summary_hides_tax_lots_only_in_its_own_account(service, account):
    text = (
        f"{account},Symbol,Quantity,CostBasisPrice,LevelOfDetail\n"
        "U1,AAPL,10,100,SUMMARY\n"
        "U1,AAPL,10,100,LOT\n"
        "U2,AAPL,5,160,LOT\n"
    )

    result = await _import(service, text)

    assert [(p.shares, p.average_cost_basis, p.rows) for p in result.positions] == [
        (Decimal(15), Decimal(120), [2, 4])
    ]
    assert [(s.row, s.reason) for s in result.skipped] == [
        (3, service_import.LOT_DETAIL_REASON)
    ]


async def test_tax_lots_are_read_when_their_summary_is_unusable(service):
    text = (
        "Symbol,Quantity,Cost per share,LevelOfDetail\n"
        "AAPL,10,n/a,SUMMARY\nAAPL,4,100,LOT\nAAPL,6,150,LOT\n"
    )

    result = await _import(service, text)

    assert [(p.shares, p.average_cost_basis, p.rows) for p in result.positions] == [
        (Decimal(10), Decimal(130), [3, 4])
    ]
    assert "AAPL may be incomplete: line 2" in result.warnings[0]


async def test_a_held_class_share_without_its_dot_is_named_in_a_warning(service):
    """Adding shares by hand must use the spelling the portfolio has."""
    await service.add_position("u", "p", "BRKB", Decimal(5), Decimal(300), None)

    result = await _import(service, f"{COST_HEADER}\nBRK.B,5,300\n", confirm=False)

    assert result.already_held == ["BRK.B"]
    assert result.warnings == [
        "BRK.B is held as BRKB. Use BRKB to add or remove its shares."
    ]


async def test_skipped_tax_lots_do_not_flag_the_ticker(service):
    result = await _import(service, csv_samples.IBKR_ACTIVITY, confirm=False)

    assert result.warnings == []


async def test_long_runs_of_skipped_lines_are_one_entry(service):
    text = f"{COST_HEADER}\nMSFT,1,2\n" + "\n" * 50

    result = await _import(service, text, confirm=False)

    [skip] = result.skipped
    assert (skip.row, skip.end_row, skip.reason) == (3, 52, "blank row")
    assert result.counts["skipped_lines"] == 50


async def test_nothing_usable_creates_no_portfolio(service):
    result = await _import(service, f"{COST_HEADER}\nAAPL,-5,100\n")

    assert result.saved is False
    assert "Nothing" in result.message
    assert _row_counts(service) == (0, 0)


async def test_an_unusable_file_raises_before_any_write(service):
    with pytest.raises(ValueError, match="no cost column"):
        await _import(service, csv_samples.VANGUARD_HOLDINGS)

    await service._ensure_schema()
    assert _row_counts(service) == (0, 0)


# ---------------------------------------------------------------------------
# sectors
# ---------------------------------------------------------------------------


async def test_sectors_are_stored_and_a_missing_one_never_blocks(
    service, lookup_sector
):
    async def lookup(_market_data, ticker):
        return {"AAPL": "Technology"}.get(ticker)

    lookup_sector.side_effect = lookup

    result = await _import(service, csv_samples.PLAIN)

    stored = {p.ticker: p.sector for p in await service._read_positions("u", "p")}
    assert stored == {"AAPL": "Technology", "MSFT": None}
    assert any("sector" in w and "MSFT" in w for w in result.warnings)
    assert not any("AAPL" in w for w in result.warnings)


async def test_a_failing_provider_does_not_fail_the_import(service, monkeypatch):
    monkeypatch.undo()
    service._market_data.get_fundamentals.side_effect = RuntimeError("Yahoo is down")

    result = await _import(service, csv_samples.PLAIN)

    assert result.saved is True
    assert set(await _stored(service)) == {"AAPL", "MSFT"}


async def test_slow_sector_lookups_stop_at_the_time_limit(
    service, lookup_sector, monkeypatch
):
    async def lookup(_market_data, ticker):
        if ticker == "MSFT":
            await asyncio.sleep(60)
        return "Technology"

    lookup_sector.side_effect = lookup
    monkeypatch.setattr(service_import, "_SECTOR_LOOKUP_SECONDS", 0.05)

    async with asyncio.timeout(5):
        await _import(service, csv_samples.PLAIN)

    stored = {p.ticker: p.sector for p in await service._read_positions("u", "p")}
    assert stored == {"AAPL": "Technology", "MSFT": None}


async def test_sector_lookups_run_a_few_at_a_time(service, lookup_sector):
    running = most = 0

    async def lookup(_market_data, _ticker):
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0.001)
        running -= 1
        return "Technology"

    lookup_sector.side_effect = lookup
    rows = "".join(f"AA{chr(65 + i)},1,2\n" for i in range(20))

    await _import(service, f"{COST_HEADER}\n{rows}")

    assert most == service_import._SECTOR_CONCURRENCY
