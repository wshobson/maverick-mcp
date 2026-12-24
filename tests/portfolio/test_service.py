"""Tests for maverick.portfolio.service.

Uses a tmp SQLite engine (matching `tests/screening/test_service.py`'s
pattern) plus a stub `MarketDataService` with deterministic quotes/frames,
including one symbol that always fails, to exercise the "never fatal"
partial-failure paths.
"""

import logging
import math
from datetime import date
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from maverick.market_data.types import (
    CompanyInfo,
    Fundamentals,
    MarketNumbers,
    Quote,
    TradingStats,
)
from maverick.platform.config import DatabaseSettings
from maverick.platform.db import create_engine_from_settings
from maverick.portfolio.config import PortfolioSettings
from maverick.portfolio.ledger import position_value
from maverick.portfolio.service import PortfolioService


def _engine(tmp_path):
    settings = DatabaseSettings(
        url=f"sqlite:///{tmp_path}/portfolio.db", use_pooling=True
    )
    return create_engine_from_settings(settings)


def _close_series(
    n: int, base: float = 100.0, trend: float = 0.05, amp: float = 5.0
) -> list[float]:
    return [base + trend * i + amp * math.sin(i / 15) for i in range(n)]


def _ohlcv_frame(
    closes: list[float], volumes: list[float] | None = None
) -> pd.DataFrame:
    n = len(closes)
    index = pd.date_range("2024-01-01", periods=n, freq="B")
    close_arr = np.array(closes, dtype=float)
    volume_arr = (
        np.array(volumes, dtype=float)
        if volumes is not None
        else np.full(n, 1_000_000.0)
    )
    return pd.DataFrame(
        {
            "Open": close_arr - 0.1,
            "High": close_arr + 0.5,
            "Low": close_arr - 0.5,
            "Close": close_arr,
            "Volume": volume_arr,
        },
        index=index,
    )


class StubMarketData:
    """Async fake matching the `MarketDataService` surface used by portfolios."""

    def __init__(
        self,
        quotes: dict[str, float] | None = None,
        frames: dict[str, pd.DataFrame] | None = None,
        quote_errors: set[str] | None = None,
        history_errors: set[str] | None = None,
        sectors: dict[str, str | None] | None = None,
        fundamentals_errors: set[str] | None = None,
    ) -> None:
        self._quotes = quotes or {}
        self._frames = frames or {}
        self._quote_errors = quote_errors or set()
        self._history_errors = history_errors or set()
        self._sectors = sectors or {}
        self._fundamentals_errors = fundamentals_errors or set()
        self.quote_calls: list[str] = []
        self.history_calls: list[tuple[str, date | None, date | None]] = []
        self.fundamentals_calls: list[str] = []

    async def get_quote(self, symbol: str) -> Quote:
        self.quote_calls.append(symbol)
        if symbol in self._quote_errors:
            raise RuntimeError(f"quote fetch failed for {symbol}")
        return Quote(
            symbol=symbol,
            price=self._quotes[symbol],
            change=0.0,
            change_percent=0.0,
            volume=1_000_000,
            timestamp="2026-07-19T00:00:00+00:00",
        )

    async def get_fundamentals(self, symbol: str) -> Fundamentals:
        self.fundamentals_calls.append(symbol)
        if symbol in self._fundamentals_errors:
            raise RuntimeError(f"fundamentals fetch failed for {symbol}")
        return Fundamentals(
            symbol=symbol,
            company=CompanyInfo(
                name=None,
                sector=self._sectors.get(symbol),
                industry=None,
                website=None,
                description=None,
            ),
            market_data=MarketNumbers(
                current_price=None,
                market_cap=None,
                enterprise_value=None,
                shares_outstanding=None,
                float_shares=None,
            ),
            valuation={},
            financials={},
            trading=TradingStats(
                avg_volume=None,
                avg_volume_10d=None,
                beta=None,
                week_52_high=None,
                week_52_low=None,
            ),
        )

    async def get_price_history(
        self,
        symbol: str,
        start: date | None,
        end: date | None,
        *,
        auto_loaded: bool = False,
    ) -> pd.DataFrame:
        self.history_calls.append((symbol, start, end))
        if symbol in self._history_errors:
            raise RuntimeError(f"history fetch failed for {symbol}")
        return self._frames.get(symbol, pd.DataFrame())


def _service(tmp_path, market_data=None, settings=None) -> PortfolioService:
    engine = _engine(tmp_path)
    return PortfolioService(
        engine,
        market_data if market_data is not None else StubMarketData(),  # ty: ignore[invalid-argument-type]  # duck-typed stub
        settings=settings,
    )


# ---------------------------------------------------------------------------
# add_position: averaging is visible through the service (via the ledger)
# ---------------------------------------------------------------------------


async def test_add_position_creates_new_position(tmp_path):
    service = _service(tmp_path)

    position = await service.add_position(
        "default",
        "My Portfolio",
        "aapl",
        Decimal("10"),
        Decimal("100"),
        "2026-01-01",
        "note",
    )

    assert position.ticker == "AAPL"
    assert position.shares == Decimal("10")
    assert position.average_cost_basis == Decimal("100")
    assert position.total_cost == Decimal("1000")
    assert position.notes == "note"


async def test_add_position_stores_looked_up_sector(tmp_path):
    market_data = StubMarketData(
        quotes={"AAPL": 150.0}, sectors={"AAPL": "  Technology  "}
    )
    service = _service(tmp_path, market_data=market_data)

    await service.add_position(
        "default", "My Portfolio", "aapl", Decimal("10"), Decimal("100")
    )
    snapshot = await service.get_portfolio("default", "My Portfolio")

    assert snapshot.positions[0].sector == "Technology"
    assert market_data.fundamentals_calls == ["AAPL"]


async def test_add_position_fundamentals_failure_stores_null_sector(tmp_path, caplog):
    market_data = StubMarketData(quotes={"AAPL": 150.0}, fundamentals_errors={"AAPL"})
    service = _service(tmp_path, market_data=market_data)

    with caplog.at_level(logging.WARNING):
        position = await service.add_position(
            "default", "My Portfolio", "AAPL", Decimal("10"), Decimal("100")
        )
    snapshot = await service.get_portfolio("default", "My Portfolio")

    assert position.sector is None
    assert snapshot.positions[0].sector is None
    assert any(
        "failed to fetch sector for AAPL, storing None" in message
        for message in caplog.messages
    )


async def test_add_position_empty_sector_stores_null(tmp_path):
    market_data = StubMarketData(quotes={"AAPL": 150.0}, sectors={"AAPL": ""})
    service = _service(tmp_path, market_data=market_data)

    position = await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("10"), Decimal("100")
    )
    snapshot = await service.get_portfolio("default", "My Portfolio")

    assert position.sector is None
    assert snapshot.positions[0].sector is None


async def test_add_position_second_lot_averages_cost_basis_via_ledger(tmp_path):
    service = _service(tmp_path)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("10"), Decimal("100"), "2026-01-01"
    )

    position = await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("10"), Decimal("120"), "2026-01-05"
    )

    assert position.shares == Decimal("20")
    assert position.total_cost == Decimal("2200")
    assert position.average_cost_basis == Decimal("110.0000")


async def test_add_position_existing_sector_skips_second_fundamentals_lookup(tmp_path):
    market_data = StubMarketData(sectors={"AAPL": "Technology"})
    service = _service(tmp_path, market_data=market_data)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("10"), Decimal("100")
    )
    market_data.fundamentals_calls.clear()

    position = await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("10"), Decimal("120")
    )

    assert market_data.fundamentals_calls == []
    assert position.sector == "Technology"


async def test_add_position_null_sector_fetches_and_backfills_on_second_lot(tmp_path):
    sectors: dict[str, str | None] = {"AAPL": None}
    market_data = StubMarketData(quotes={"AAPL": 150.0}, sectors=sectors)
    service = _service(tmp_path, market_data=market_data)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("10"), Decimal("100")
    )
    sectors["AAPL"] = "Technology"
    market_data.fundamentals_calls.clear()

    position = await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("10"), Decimal("120")
    )
    snapshot = await service.get_portfolio("default", "My Portfolio")

    assert market_data.fundamentals_calls == ["AAPL"]
    assert position.sector == "Technology"
    assert snapshot.positions[0].sector == "Technology"


async def test_add_position_second_lot_with_naive_date_against_stored_aware_date(
    tmp_path,
):
    """Regression: the first lot's purchase_date round-trips through
    storage picking up UTC tzinfo; a second, differently-formatted (naive)
    date must not blow up the ledger's earliest-date-wins comparison."""
    service = _service(tmp_path)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("10"), Decimal("100"), "2026-01-01"
    )

    position = await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("10"), Decimal("120"), "2026-01-05"
    )

    assert position.shares == Decimal("20")
    # The earliest (normalized-to-UTC) purchase_date must win: the first
    # lot's "2026-01-01" predates the second lot's "2026-01-05".
    assert position.purchase_date == "2026-01-01T00:00:00+00:00"


async def test_class_shares_are_one_position_however_they_are_spelled(tmp_path):
    service = _service(tmp_path)

    for spelling in ("BRK.B", "brk/b", "BRK B", "BRK-B"):
        position = await service.add_position(
            "default", "My Portfolio", spelling, Decimal("1"), Decimal("100")
        )
    assert position.ticker == "BRK.B"
    assert position.shares == Decimal("4")

    removed = await service.remove_position("default", "My Portfolio", "BRK/B")
    assert removed.position_fully_closed


@pytest.mark.parametrize("ticker", ["BRK.", ".B", "BRK.BB", "B-R-K", "VOD.L", "BMW.F"])
async def test_other_punctuated_tickers_are_still_rejected(tmp_path, ticker):
    """`VOD.L` is a London listing, not a class share, and is not in dollars."""
    service = _service(tmp_path)

    with pytest.raises(ValueError, match="Invalid ticker"):
        await service.add_position(
            "default", "My Portfolio", ticker, Decimal("1"), Decimal("100")
        )


async def test_add_position_rejects_invalid_ticker(tmp_path):
    service = _service(tmp_path)

    with pytest.raises(ValueError, match="Invalid ticker"):
        await service.add_position(
            "default",
            "My Portfolio",
            "TOOLONGTICKER",
            Decimal("1"),
            Decimal("1"),
            "2026-01-01",
        )


async def test_add_position_rejects_non_positive_shares(tmp_path):
    service = _service(tmp_path)

    with pytest.raises(ValueError, match="Shares must be positive"):
        await service.add_position(
            "default",
            "My Portfolio",
            "AAPL",
            Decimal("0"),
            Decimal("100"),
            "2026-01-01",
        )


async def test_add_position_rejects_shares_over_settings_max(tmp_path):
    service = _service(tmp_path, settings=PortfolioSettings(max_shares=100))

    with pytest.raises(ValueError, match="too large"):
        await service.add_position(
            "default",
            "My Portfolio",
            "AAPL",
            Decimal("101"),
            Decimal("100"),
            "2026-01-01",
        )


async def test_add_position_rejects_price_over_settings_max(tmp_path):
    service = _service(tmp_path, settings=PortfolioSettings(max_price=50))

    with pytest.raises(ValueError, match="too large"):
        await service.add_position(
            "default", "My Portfolio", "AAPL", Decimal("1"), Decimal("51"), "2026-01-01"
        )


@pytest.mark.parametrize(
    ("shares", "price", "reason"),
    [
        ("0.001", "0.01", "total cost rounds to 0 at 4"),
        ("0.000000004", "100", "total cost rounds to 0 at 4"),
        ("1", "0.00004", "total cost rounds to 0 at 4"),
        ("0.000000004", "20000", "share count rounds to 0 at 8"),
        ("10", "0.00004", "average cost basis rounds to 0 at 4"),
    ],
)
async def test_add_position_rejects_a_position_too_small_to_store(
    tmp_path, shares, price, reason
):
    service = _service(tmp_path)

    with pytest.raises(ValueError) as excinfo:
        await service.add_position(
            "default",
            "My Portfolio",
            "AAPL",
            Decimal(shares),
            Decimal(price),
            "2026-01-01",
        )

    assert str(excinfo.value) == (
        f"Position too small: {reason} decimal places (shares={shares}, price={price})."
    )
    snapshot = await service.get_portfolio("default", "My Portfolio")
    assert snapshot.positions == []


async def test_add_position_rejects_a_merge_whose_basis_rounds_to_zero(tmp_path):
    service = _service(tmp_path)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("1"), Decimal("0.0001"), "2026-01-01"
    )

    # (0.0001 + 10 * 0.00001) / 11 = 0.0000181..., which rounds to 0.0000.
    with pytest.raises(ValueError) as excinfo:
        await service.add_position(
            "default",
            "My Portfolio",
            "AAPL",
            Decimal("10"),
            Decimal("0.00001"),
            "2026-01-02",
        )

    assert str(excinfo.value) == (
        "Position too small: average cost basis rounds to 0 at 4 decimal places "
        "(shares=10, price=0.00001)."
    )
    snapshot = await service.get_portfolio("default", "My Portfolio")
    assert snapshot.positions[0].shares == Decimal("1")


async def test_add_position_defaults_purchase_date_to_today(tmp_path):
    service = _service(tmp_path)

    position = await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("1"), Decimal("100")
    )

    assert position.purchase_date.startswith(date.today().isoformat())


# ---------------------------------------------------------------------------
# remove_position / clear_portfolio: also flow through the ledger
# ---------------------------------------------------------------------------


async def test_remove_position_partial_keeps_basis_via_ledger(tmp_path):
    service = _service(tmp_path)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("20"), Decimal("160"), "2026-01-01"
    )

    result = await service.remove_position(
        "default", "My Portfolio", "AAPL", Decimal("10")
    )

    assert result.shares_removed == Decimal("10")
    assert result.position_fully_closed is False
    snapshot = await service.get_portfolio("default", "My Portfolio")
    assert snapshot.positions[0].shares == Decimal("10")
    assert snapshot.positions[0].average_cost_basis == Decimal("160")


async def test_remove_position_full_close_removes_row(tmp_path):
    service = _service(tmp_path)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("10"), Decimal("100"), "2026-01-01"
    )

    result = await service.remove_position("default", "My Portfolio", "AAPL")

    assert result.position_fully_closed is True
    assert result.shares_removed == Decimal("10")
    snapshot = await service.get_portfolio("default", "My Portfolio")
    assert snapshot.positions == []


@pytest.mark.parametrize("price", ["100", "6000"], ids=["error", "dust"])
async def test_selling_exactly_the_shares_bought_closes_the_position(tmp_path, price):
    # The tools build Decimals with Decimal(str(float)). The purchase stores
    # 0.12345679 shares. Subtracting the unrounded sale left 0.00000001:
    # at 100 its cost rounded to 0 (a validation error), at 6000 it stayed
    # behind as dust.
    service = _service(tmp_path)
    await service.add_position(
        "default",
        "My Portfolio",
        "AAPL",
        Decimal(str(0.123456785)),
        Decimal(price),
        "2026-01-01",
    )

    result = await service.remove_position(
        "default", "My Portfolio", "AAPL", Decimal(str(0.123456785))
    )

    assert result.position_fully_closed is True
    assert result.shares_removed == Decimal("0.12345679")
    snapshot = await service.get_portfolio("default", "My Portfolio")
    assert snapshot.positions == []


async def test_partial_sale_rounds_the_sale_amount_before_subtracting(tmp_path):
    service = _service(tmp_path)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("1"), Decimal("100"), "2026-01-01"
    )

    result = await service.remove_position(
        "default", "My Portfolio", "AAPL", Decimal("0.123456785")
    )

    assert result.position_fully_closed is False
    assert result.shares_removed == Decimal("0.12345679")
    snapshot = await service.get_portfolio("default", "My Portfolio")
    assert snapshot.positions[0].shares == Decimal("0.87654321")
    assert snapshot.positions[0].total_cost == Decimal("87.6543")


@pytest.mark.parametrize(
    ("held", "price", "sold"),
    [("1", "100", "0.99999999"), ("100", "0.01", "99.999")],
)
async def test_partial_sale_leaving_a_zero_cost_remainder_closes_the_position(
    tmp_path, held, price, sold
):
    # 0.00000001 * 100 and 0.001 * 0.01 both round to 0.0000.
    service = _service(tmp_path)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal(held), Decimal(price), "2026-01-01"
    )

    result = await service.remove_position(
        "default", "My Portfolio", "AAPL", Decimal(sold)
    )

    assert result.position_fully_closed is True
    assert result.shares_removed == Decimal(held)
    snapshot = await service.get_portfolio("default", "My Portfolio")
    assert snapshot.positions == []


async def test_remove_position_not_found_raises(tmp_path):
    service = _service(tmp_path)

    with pytest.raises(ValueError, match="not found"):
        await service.remove_position("default", "My Portfolio", "AAPL")


async def test_clear_portfolio_returns_count_and_empties(tmp_path):
    service = _service(tmp_path)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("1"), Decimal("100"), "2026-01-01"
    )
    await service.add_position(
        "default", "My Portfolio", "MSFT", Decimal("1"), Decimal("100"), "2026-01-01"
    )

    count = await service.clear_portfolio("default", "My Portfolio")

    assert count == 2
    snapshot = await service.get_portfolio("default", "My Portfolio")
    assert snapshot.positions == []


async def test_clear_empty_portfolio_returns_zero(tmp_path):
    service = _service(tmp_path)

    assert await service.clear_portfolio("default", "My Portfolio") == 0


# ---------------------------------------------------------------------------
# get_portfolio: live prices under Semaphore(4), a failed quote never fatal
# ---------------------------------------------------------------------------


async def test_get_portfolio_empty_returns_zero_metrics(tmp_path):
    service = _service(tmp_path)

    snapshot = await service.get_portfolio("default", "My Portfolio")

    assert snapshot.positions == []
    assert snapshot.metrics.position_count == 0
    assert snapshot.metrics.total_invested == Decimal("0")
    assert snapshot.sector_exposure == {}


async def test_get_portfolio_failed_quote_leaves_price_fields_none_but_metrics_fallback(
    tmp_path,
):
    market_data = StubMarketData(quotes={"AAPL": 150.0}, quote_errors={"MSFT"})
    service = _service(tmp_path, market_data=market_data)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("10"), Decimal("100"), "2026-01-01"
    )
    await service.add_position(
        "default", "My Portfolio", "MSFT", Decimal("5"), Decimal("200"), "2026-01-01"
    )

    snapshot = await service.get_portfolio("default", "My Portfolio")

    by_ticker = {p.ticker: p for p in snapshot.positions}
    aapl = by_ticker["AAPL"]
    assert aapl.current_price == 150.0
    assert aapl.current_value == 1500.0
    assert aapl.unrealized_pnl == 500.0
    assert aapl.unrealized_pnl_percent == 50.0

    msft = by_ticker["MSFT"]
    assert msft.current_price is None
    assert msft.current_value is None
    assert msft.unrealized_pnl is None
    assert msft.unrealized_pnl_percent is None

    # Aggregate metrics still fall back to MSFT's average cost basis (the
    # ledger's built-in fallback), so the whole read never fails.
    assert snapshot.metrics.total_invested == Decimal("2000")
    assert snapshot.metrics.total_value == 2500.0
    assert snapshot.metrics.total_pnl == 500.0
    assert snapshot.metrics.total_pnl_percent == 25.0
    assert snapshot.metrics.position_count == 2
    assert set(market_data.quote_calls) == {"AAPL", "MSFT"}


async def test_get_portfolio_sector_exposure_uses_quote_fallback_and_unknown_bucket(
    tmp_path,
):
    market_data = StubMarketData(
        quotes={"AAPL": 150.0},
        quote_errors={"MSFT"},
        sectors={"AAPL": "Technology", "MSFT": None},
    )
    service = _service(tmp_path, market_data=market_data)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("10"), Decimal("100")
    )
    await service.add_position(
        "default", "My Portfolio", "MSFT", Decimal("5"), Decimal("200")
    )

    snapshot = await service.get_portfolio("default", "My Portfolio")

    assert snapshot.sector_exposure == {"Technology": 0.6, "Unknown": 0.4}
    assert sum(snapshot.sector_exposure.values()) == pytest.approx(1.0)


async def test_get_portfolio_sector_exposure_uses_unrounded_position_values(tmp_path):
    market_data = StubMarketData(
        quotes={"AAPL": 1.004, "MSFT": 2.004},
        sectors={"AAPL": "Technology", "MSFT": "Industrials"},
    )
    service = _service(tmp_path, market_data=market_data)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("1"), Decimal("1")
    )
    await service.add_position(
        "default", "My Portfolio", "MSFT", Decimal("1"), Decimal("2")
    )

    snapshot = await service.get_portfolio("default", "My Portfolio")

    assert snapshot.sector_exposure == {"Technology": 0.3338, "Industrials": 0.6662}
    assert sum(snapshot.sector_exposure.values()) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# correlation_analysis: auto-fill, calendar pad, correlation_min_rows guard
# ---------------------------------------------------------------------------


async def _seeded_correlation_service(
    tmp_path, n: int = 60, settings=None
) -> PortfolioService:
    base = _close_series(n)
    aapl = base
    msft = [c * 1.5 for c in base]  # perfectly positively correlated returns
    tlt = [400.0 - c for c in base]  # strongly negatively correlated returns
    market_data = StubMarketData(
        frames={
            "AAPL": _ohlcv_frame(aapl),
            "MSFT": _ohlcv_frame(msft),
            "TLT": _ohlcv_frame(tlt),
        }
    )
    return _service(tmp_path, market_data=market_data, settings=settings)


async def test_correlation_analysis_explicit_tickers_finds_high_pair_and_hedge(
    tmp_path,
):
    service = await _seeded_correlation_service(tmp_path)

    result = await service.correlation_analysis(
        "default", "My Portfolio", tickers=["AAPL", "MSFT", "TLT"], days=50
    )

    assert result.portfolio_context is None
    assert result.period_days == 50
    assert result.data_points >= service.settings.correlation_min_rows
    pairs = {tuple(sorted(p["pair"])) for p in result.high_correlation_pairs}
    assert ("AAPL", "MSFT") in pairs
    hedge_pairs = {tuple(sorted(p["pair"])) for p in result.hedges}
    assert ("AAPL", "TLT") in hedge_pairs
    assert result.matrix["AAPL"]["AAPL"] == pytest.approx(1.0)
    assert result.recommendation in {
        "Well diversified",
        "Moderately diversified",
        "Consider adding uncorrelated assets",
    }


async def test_correlation_analysis_autofills_from_portfolio_and_sets_context(tmp_path):
    service = await _seeded_correlation_service(tmp_path)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("1"), Decimal("100"), "2026-01-01"
    )
    await service.add_position(
        "default", "My Portfolio", "MSFT", Decimal("1"), Decimal("100"), "2026-01-01"
    )

    result = await service.correlation_analysis(
        "default", "My Portfolio", tickers=None, days=50
    )

    assert result.portfolio_context == {
        "using_portfolio": True,
        "portfolio_name": "My Portfolio",
        "position_count": 2,
    }


async def test_correlation_analysis_raises_when_fewer_than_two_holdings(tmp_path):
    service = await _seeded_correlation_service(tmp_path)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("1"), Decimal("100"), "2026-01-01"
    )

    with pytest.raises(ValueError, match="at least 2 tickers"):
        await service.correlation_analysis(
            "default", "My Portfolio", tickers=None, days=50
        )


async def test_correlation_analysis_raises_when_single_explicit_ticker(tmp_path):
    service = await _seeded_correlation_service(tmp_path)

    with pytest.raises(ValueError, match="At least two tickers"):
        await service.correlation_analysis(
            "default", "My Portfolio", tickers=["AAPL"], days=50
        )


async def test_correlation_analysis_guard_raises_on_insufficient_rows(tmp_path):
    short_frame = _ohlcv_frame(_close_series(10))
    market_data = StubMarketData(
        frames={"AAPL": short_frame, "MSFT": _ohlcv_frame(_close_series(10, base=90.0))}
    )
    service = _service(tmp_path, market_data=market_data)

    with pytest.raises(ValueError, match="Insufficient data points"):
        await service.correlation_analysis(
            "default", "My Portfolio", tickers=["AAPL", "MSFT"], days=10
        )


# ---------------------------------------------------------------------------
# compare_tickers: ranks, portfolio_context
# ---------------------------------------------------------------------------


async def test_compare_tickers_ranks_best_performer_and_strongest_trend(tmp_path):
    n = 60
    winner = [100.0 + i * 2.0 for i in range(n)]  # strong steady uptrend
    loser = [200.0 - i * 1.0 for i in range(n)]  # steady downtrend
    market_data = StubMarketData(
        frames={"WIN": _ohlcv_frame(winner), "LOSE": _ohlcv_frame(loser)}
    )
    service = _service(tmp_path, market_data=market_data)

    result = await service.compare_tickers(
        "default", "My Portfolio", tickers=["WIN", "LOSE"], days=40
    )

    assert result.best_performer == "WIN"
    assert result.strongest_trend == "WIN"
    assert result.portfolio_context is None
    assert result.period_days == 40
    assert result.comparison["WIN"]["rankings"]["performance_rank"] == 1
    assert result.comparison["LOSE"]["rankings"]["performance_rank"] == 2


async def test_compare_tickers_autofills_from_portfolio_and_sets_context(tmp_path):
    n = 60
    market_data = StubMarketData(
        frames={
            "AAPL": _ohlcv_frame(_close_series(n)),
            "MSFT": _ohlcv_frame(_close_series(n, base=200.0)),
        }
    )
    service = _service(tmp_path, market_data=market_data)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("1"), Decimal("100"), "2026-01-01"
    )
    await service.add_position(
        "default", "My Portfolio", "MSFT", Decimal("1"), Decimal("100"), "2026-01-01"
    )

    result = await service.compare_tickers(
        "default", "My Portfolio", tickers=None, days=40
    )

    assert result.portfolio_context == {
        "using_portfolio": True,
        "portfolio_name": "My Portfolio",
        "position_count": 2,
    }


async def test_compare_tickers_raises_when_single_explicit_ticker(tmp_path):
    service = _service(tmp_path)

    with pytest.raises(ValueError, match="At least two tickers"):
        await service.compare_tickers(
            "default", "My Portfolio", tickers=["AAPL"], days=40
        )


async def test_compare_tickers_raises_on_missing_price_data(tmp_path):
    market_data = StubMarketData(frames={"AAPL": _ohlcv_frame(_close_series(60))})
    service = _service(tmp_path, market_data=market_data)

    with pytest.raises(ValueError, match="Insufficient price data"):
        await service.compare_tickers(
            "default", "My Portfolio", tickers=["AAPL", "NODATA"], days=40
        )


# ---------------------------------------------------------------------------
# risk_adjusted_analysis: ATR sizing + existing-position block via the ledger
# ---------------------------------------------------------------------------


def _risk_frame() -> pd.DataFrame:
    n = 25
    closes = [100.0 + i * (50.0 / (n - 1)) for i in range(n)]
    return _ohlcv_frame(closes)


async def test_risk_adjusted_analysis_basic_fields(tmp_path):
    market_data = StubMarketData(frames={"AAPL": _risk_frame()})
    service = _service(tmp_path, market_data=market_data)

    result = await service.risk_adjusted_analysis(
        "default", "My Portfolio", "aapl", 50.0
    )

    assert result.ticker == "AAPL"
    assert result.current_price == 150.0
    assert result.atr > 0
    assert result.risk_level == 50.0
    assert set(result.position_sizing) == {
        "suggested_position_size",
        "max_shares",
        "position_value",
        "percent_of_portfolio",
    }
    assert set(result.stop_loss) == {
        "stop_loss",
        "stop_loss_percent",
        "max_risk_amount",
    }
    assert set(result.entry_strategy) == {"immediate_entry", "scale_in_levels"}
    assert set(result.targets) == {
        "price_target",
        "profit_potential",
        "risk_reward_ratio",
    }
    assert result.analysis is not None
    assert result.analysis["strategy_type"] == "moderate"
    assert result.existing_position is None


async def test_risk_adjusted_analysis_existing_position_computed_via_ledger(tmp_path):
    market_data = StubMarketData(frames={"AAPL": _risk_frame()})
    service = _service(tmp_path, market_data=market_data)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("10"), Decimal("100"), "2026-01-01"
    )

    result = await service.risk_adjusted_analysis(
        "default", "My Portfolio", "AAPL", 50.0
    )

    # Cross-check against the ledger directly: the service must not
    # recompute this with float math of its own.
    from maverick.portfolio.types import PositionPayload

    position = PositionPayload(
        ticker="AAPL",
        shares=Decimal("10"),
        average_cost_basis=Decimal("100"),
        total_cost=Decimal("1000"),
        purchase_date="2026-01-01",
    )
    value, pnl, pnl_percent = position_value(
        position, Decimal(str(result.current_price))
    )

    assert result.existing_position is not None
    assert result.existing_position["shares_owned"] == 10.0
    assert result.existing_position["average_cost_basis"] == 100.0
    assert result.existing_position["total_invested"] == 1000.0
    assert result.existing_position["current_value"] == float(value)
    assert result.existing_position["unrealized_pnl"] == float(pnl)
    assert result.existing_position["unrealized_pnl_pct"] == float(pnl_percent)
    assert (
        result.existing_position["position_recommendation"]
        == "Consider taking partial profits"
    )


async def test_risk_adjusted_analysis_raises_on_insufficient_data(tmp_path):
    market_data = StubMarketData(frames={"AAPL": pd.DataFrame()})
    service = _service(tmp_path, market_data=market_data)

    with pytest.raises(ValueError, match="Insufficient data"):
        await service.risk_adjusted_analysis("default", "My Portfolio", "AAPL", 50.0)


async def test_risk_adjusted_analysis_rejects_invalid_ticker(tmp_path):
    service = _service(tmp_path)

    with pytest.raises(ValueError, match="Invalid ticker"):
        await service.risk_adjusted_analysis(
            "default", "My Portfolio", "TOOLONGTICKER", 50.0
        )


# ---------------------------------------------------------------------------
# risk dashboard: get_risk_dashboard / check_position_risk /
# get_regime_adjusted_sizing / get_risk_alerts
# ---------------------------------------------------------------------------


def _spy_frame(n: int = 60, start: float = 100.0) -> pd.DataFrame:
    """A mild uptrend SPY series -- long enough (>= 51 rows) for the regime
    detector's trend factor to engage."""
    return _ohlcv_frame([start + i * 0.5 for i in range(n)])


async def test_get_risk_dashboard_seeded_positions_via_service_reads(tmp_path):
    market_data = StubMarketData(
        quotes={"AAPL": 150.0, "MSFT": 100.0},
        sectors={"AAPL": "Technology", "MSFT": None},
    )
    service = _service(tmp_path, market_data=market_data)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("10"), Decimal("100"), "2026-01-01"
    )
    await service.add_position(
        "default", "My Portfolio", "MSFT", Decimal("10"), Decimal("100"), "2026-01-01"
    )

    result = await service.get_risk_dashboard("default", "My Portfolio")

    # value = 10*150 + 10*100 = 2500; Technology = 60%, Unknown = 40%.
    assert result.total_value == 2500.0
    assert result.sector_concentration == {"Technology": 0.6, "Unknown": 0.4}
    assert result.position_count == 2
    assert set(market_data.quote_calls) == {"AAPL", "MSFT"}


async def test_get_risk_dashboard_empty_portfolio_returns_zero_dashboard(tmp_path):
    service = _service(tmp_path)

    result = await service.get_risk_dashboard("default", "My Portfolio")

    assert result.total_value == 0.0
    assert result.position_count == 0


async def test_get_risk_dashboard_failed_quote_falls_back_to_cost_basis(tmp_path):
    market_data = StubMarketData(quotes={}, quote_errors={"AAPL"})
    service = _service(tmp_path, market_data=market_data)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("10"), Decimal("100"), "2026-01-01"
    )

    result = await service.get_risk_dashboard("default", "My Portfolio")

    # Unlike get_portfolio (None on failure), risk exposures fall back to
    # cost basis -- value = 10 * 100 = 1000, zero P&L.
    assert result.total_value == 1000.0
    assert result.total_pnl == 0.0


async def test_check_position_risk_projects_against_seeded_holdings(tmp_path):
    market_data = StubMarketData(quotes={"AAPL": 150.0})
    service = _service(tmp_path, market_data=market_data)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("10"), Decimal("100"), "2026-01-01"
    )

    result = await service.check_position_risk(
        "default", "My Portfolio", "msft", 10, 200.0
    )

    assert result.current.total_value == 1500.0
    assert result.projected.total_value == 1500.0 + 2000.0
    assert result.new_position.ticker == "MSFT"


async def test_check_position_risk_new_ticker_uses_looked_up_sector(tmp_path):
    market_data = StubMarketData(sectors={"MSFT": "Technology"})
    service = _service(tmp_path, market_data=market_data)

    result = await service.check_position_risk(
        "default", "My Portfolio", "MSFT", 10, 200.0
    )

    assert result.projected.sector_concentration == {"Technology": 1.0}


async def test_check_position_risk_held_ticker_reuses_sector_without_lookup(tmp_path):
    market_data = StubMarketData(quotes={"AAPL": 150.0}, sectors={"AAPL": "Technology"})
    service = _service(tmp_path, market_data=market_data)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("10"), Decimal("100")
    )
    market_data.fundamentals_calls.clear()

    result = await service.check_position_risk(
        "default", "My Portfolio", "AAPL", 5, 160.0
    )

    assert market_data.fundamentals_calls == []
    assert result.projected.sector_concentration == {"Technology": 1.0}


async def test_check_position_risk_held_null_sector_uses_fresh_lookup(tmp_path):
    sectors: dict[str, str | None] = {"AAPL": None}
    market_data = StubMarketData(quotes={"AAPL": 150.0}, sectors=sectors)
    service = _service(tmp_path, market_data=market_data)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("10"), Decimal("100")
    )
    sectors["AAPL"] = "Technology"
    market_data.fundamentals_calls.clear()

    result = await service.check_position_risk(
        "default", "My Portfolio", "AAPL", 5, 160.0
    )

    assert market_data.fundamentals_calls == ["AAPL"]
    assert result.projected.sector_concentration == {"Technology": 1.0}


async def test_check_position_risk_rejects_invalid_ticker(tmp_path):
    service = _service(tmp_path)

    with pytest.raises(ValueError, match="Invalid ticker"):
        await service.check_position_risk(
            "default", "My Portfolio", "TOOLONGTICKER", 1, 100.0
        )


async def test_get_regime_adjusted_sizing_detects_regime_from_spy_history(tmp_path):
    market_data = StubMarketData(frames={"SPY": _spy_frame()})
    service = _service(tmp_path, market_data=market_data)

    result = await service.get_regime_adjusted_sizing(100000, 50, 45, 2.0)

    assert result.regime in {"bull", "choppy", "transitional", "bear"}
    assert market_data.history_calls[0][0] == "SPY"
    assert market_data.history_calls[0][1] is not None  # start date always set


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("account_size", -1.0),
        ("entry_price", 0.0),
        ("stop_loss", float("nan")),
        ("risk_pct", float("inf")),
    ],
)
async def test_get_regime_adjusted_sizing_rejects_before_history_fetch(
    tmp_path, field, value
):
    market_data = StubMarketData(history_errors={"SPY"})
    service = _service(tmp_path, market_data=market_data)
    arguments = {
        "account_size": 100000.0,
        "entry_price": 50.0,
        "stop_loss": 45.0,
        "risk_pct": 2.0,
    }
    arguments[field] = value

    with pytest.raises(ValueError, match=field):
        await service.get_regime_adjusted_sizing(**arguments)

    assert market_data.history_calls == []


@pytest.mark.parametrize(("stop_loss", "risk_pct"), [(45.0, 0.0), (50.0, 2.0)])
async def test_get_regime_adjusted_sizing_preserves_zero_shares_contract(
    tmp_path, stop_loss, risk_pct
):
    market_data = StubMarketData(frames={"SPY": _spy_frame()})
    service = _service(tmp_path, market_data=market_data)

    result = await service.get_regime_adjusted_sizing(100000, 50, stop_loss, risk_pct)

    assert result.shares == 0
    assert market_data.history_calls[0][0] == "SPY"


@pytest.mark.parametrize(
    ("market_data", "reason"),
    [
        (StubMarketData(history_errors={"SPY"}), "could not be fetched"),
        (StubMarketData(frames={"SPY": pd.DataFrame()}), "found 0"),
        (StubMarketData(frames={"SPY": _spy_frame(n=50)}), "found 50"),
        (
            StubMarketData(frames={"SPY": _spy_frame().assign(Close=float("nan"))}),
            "found 0",
        ),
    ],
    ids=["failed", "empty", "too-few", "no-closes"],
)
async def test_get_regime_adjusted_sizing_without_a_regime_is_an_error(
    tmp_path, market_data, reason
):
    service = _service(tmp_path, market_data=market_data)

    with pytest.raises(ValueError, match="regime could not be determined") as error:
        await service.get_regime_adjusted_sizing(100000, 50, 45, 2.0)

    assert reason in str(error.value)


async def test_get_regime_adjusted_sizing_needs_51_spy_closes(tmp_path):
    market_data = StubMarketData(frames={"SPY": _spy_frame(n=51)})
    service = _service(tmp_path, market_data=market_data)

    result = await service.get_regime_adjusted_sizing(100000, 50, 45, 2.0)

    assert result.shares > 0


async def test_get_risk_alerts_reports_position_count_and_alerts(tmp_path):
    market_data = StubMarketData(quotes={"AAPL": 80.0})
    service = _service(tmp_path, market_data=market_data)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("10"), Decimal("100"), "2026-01-01"
    )

    result = await service.get_risk_alerts("default", "My Portfolio")

    assert result.position_count == 1
    assert result.alert_count == len(result.alerts)
    assert any(a.alert_type == "drawdown" for a in result.alerts)


async def test_get_risk_alerts_empty_portfolio_reports_zero_position_count(tmp_path):
    service = _service(tmp_path)

    result = await service.get_risk_alerts("default", "My Portfolio")

    assert result.position_count == 0
    assert result.alert_count == 0
    assert result.alerts == []


# ---------------------------------------------------------------------------
# watchlists: create_watchlist / add_watchlist_item / remove_watchlist_item /
# watchlist_brief -- orchestration delegated to service_watchlist.py
# ---------------------------------------------------------------------------


async def test_create_watchlist_round_trips_via_service(tmp_path):
    service = _service(tmp_path)

    result = await service.create_watchlist("Tech Movers", "High-beta names")

    assert result.id is not None
    assert result.name == "Tech Movers"
    assert result.description == "High-beta names"


async def test_create_watchlist_rejects_duplicate_name(tmp_path):
    service = _service(tmp_path)
    await service.create_watchlist("Dup", None)

    with pytest.raises(ValueError, match="already exists"):
        await service.create_watchlist("Dup", None)


async def test_add_watchlist_item_normalizes_symbol_and_persists(tmp_path):
    service = _service(tmp_path)
    watchlist = await service.create_watchlist("My List", None)

    item = await service.add_watchlist_item(watchlist.id, "aapl", "Watching")

    assert item.symbol == "AAPL"
    assert item.watchlist_id == watchlist.id
    assert item.notes == "Watching"


async def test_add_watchlist_item_accepts_punctuated_tickers(tmp_path):
    """Watchlist symbols are only uppercased, not alnum-validated (unlike
    `_normalize_ticker`) -- legacy accepted tickers like `BRK.B`."""
    service = _service(tmp_path)
    watchlist = await service.create_watchlist("My List", None)

    item = await service.add_watchlist_item(watchlist.id, "brk.b", None)

    assert item.symbol == "BRK.B"


async def test_add_watchlist_item_duplicate_symbol_creates_two_entries(tmp_path):
    service = _service(tmp_path)
    watchlist = await service.create_watchlist("My List", None)

    await service.add_watchlist_item(watchlist.id, "AAPL", "first")
    await service.add_watchlist_item(watchlist.id, "AAPL", "second")

    brief = await service.watchlist_brief(watchlist.id)
    assert brief.count == 2


async def test_remove_watchlist_item_returns_removed_true_when_present(tmp_path):
    service = _service(tmp_path)
    watchlist = await service.create_watchlist("My List", None)
    await service.add_watchlist_item(watchlist.id, "AAPL", None)

    result = await service.remove_watchlist_item(watchlist.id, "aapl")

    assert result.removed is True
    assert result.symbol == "AAPL"
    assert result.watchlist_id == watchlist.id


async def test_remove_watchlist_item_returns_removed_false_when_absent(tmp_path):
    service = _service(tmp_path)
    watchlist = await service.create_watchlist("My List", None)

    result = await service.remove_watchlist_item(watchlist.id, "AAPL")

    assert result.removed is False


async def test_watchlist_brief_includes_latest_price_via_market_data(tmp_path):
    market_data = StubMarketData(quotes={"AAPL": 175.50, "MSFT": 410.0})
    service = _service(tmp_path, market_data=market_data)
    watchlist = await service.create_watchlist("My List", None)
    await service.add_watchlist_item(watchlist.id, "AAPL", "note-a")
    await service.add_watchlist_item(watchlist.id, "MSFT", "note-b")

    brief = await service.watchlist_brief(watchlist.id)

    assert brief.watchlist_id == watchlist.id
    assert brief.count == 2
    prices = {item.symbol: item.current_price for item in brief.items}
    assert prices == {"AAPL": 175.50, "MSFT": 410.0}
    notes = {item.symbol: item.notes for item in brief.items}
    assert notes == {"AAPL": "note-a", "MSFT": "note-b"}
    assert all(item.days_on_watchlist == 0 for item in brief.items)


async def test_watchlist_brief_failed_quote_leaves_price_none_but_not_fatal(tmp_path):
    market_data = StubMarketData(quotes={"AAPL": 175.50}, quote_errors={"MSFT"})
    service = _service(tmp_path, market_data=market_data)
    watchlist = await service.create_watchlist("My List", None)
    await service.add_watchlist_item(watchlist.id, "AAPL", None)
    await service.add_watchlist_item(watchlist.id, "MSFT", None)

    brief = await service.watchlist_brief(watchlist.id)

    prices = {item.symbol: item.current_price for item in brief.items}
    assert prices == {"AAPL": 175.50, "MSFT": None}


async def test_watchlist_brief_empty_watchlist_returns_zero_count(tmp_path):
    service = _service(tmp_path)
    watchlist = await service.create_watchlist("My List", None)

    brief = await service.watchlist_brief(watchlist.id)

    assert brief.count == 0
    assert brief.items == []


async def test_watchlist_brief_unknown_watchlist_id_raises_not_found(tmp_path):
    service = _service(tmp_path)

    with pytest.raises(ValueError, match="Watchlist 999999 not found"):
        await service.watchlist_brief(999999)


async def test_watchlist_operations_carry_over_against_a_preexisting_legacy_database(
    tmp_path,
):
    """The real carry-over scenario named in `watchlist.py`'s module
    docstring: a pre-existing database already has `watchlists`/
    `watchlist_items` created by the now-deleted legacy `maverick_mcp.
    services.watchlist.models` declarative models (`TimestampMixin` -> NOT
    NULL `created_at`/`updated_at`, Python-side defaults only, no
    `server_default`). `ensure_schema`'s checkfirst behavior means the new
    stack sees the tables already present and never re-creates them -- it
    has to write into the legacy shape as-is. Exercises
    create/add/remove/brief end to end against that exact shape. The legacy
    package is gone, so the shape is reconstructed inline here (plain
    `Table` objects, not ORM classes) rather than imported."""
    from sqlalchemy import (
        Column,
        DateTime,
        Integer,
        MetaData,
        String,
        Table,
        Text,
    )

    legacy_metadata = MetaData()
    watchlists_table = Table(
        "watchlists",
        legacy_metadata,
        Column("id", Integer, primary_key=True, autoincrement=True),
        Column("name", String(255), unique=True, nullable=False),
        Column("description", Text, nullable=True),
        Column("created_at", DateTime(timezone=True), nullable=False),
        Column("updated_at", DateTime(timezone=True), nullable=False),
    )
    watchlist_items_table = Table(
        "watchlist_items",
        legacy_metadata,
        Column("id", Integer, primary_key=True, autoincrement=True),
        Column("watchlist_id", Integer, nullable=False, index=True),
        Column("symbol", String(10), nullable=False, index=True),
        Column("added_at", DateTime(timezone=True), nullable=False),
        Column("notes", Text, nullable=True),
        Column("created_at", DateTime(timezone=True), nullable=False),
        Column("updated_at", DateTime(timezone=True), nullable=False),
    )

    engine = _engine(tmp_path)
    legacy_metadata.create_all(engine, tables=[watchlists_table, watchlist_items_table])

    market_data = StubMarketData(quotes={"AAPL": 175.50})
    service = PortfolioService(engine, market_data)  # ty: ignore[invalid-argument-type]  # duck-typed stub

    watchlist = await service.create_watchlist("Legacy Carry-Over", None)
    item = await service.add_watchlist_item(watchlist.id, "aapl", "note")
    assert item.symbol == "AAPL"

    brief = await service.watchlist_brief(watchlist.id)
    assert brief.count == 1
    assert brief.items[0].current_price == 175.50

    result = await service.remove_watchlist_item(watchlist.id, "AAPL")
    assert result.removed is True


async def test_add_position_rejects_a_merge_whose_new_shares_round_to_zero(tmp_path):
    # 0.000000004 shares round to 0, but at 1,000,000 they would still add
    # 0.0040 to the total cost and move the basis without adding any shares.
    service = _service(tmp_path)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("1"), Decimal("100"), "2026-01-01"
    )

    with pytest.raises(ValueError) as excinfo:
        await service.add_position(
            "default",
            "My Portfolio",
            "AAPL",
            Decimal("0.000000004"),
            Decimal("1000000"),
            "2026-01-02",
        )

    assert str(excinfo.value) == (
        "Position too small: share count rounds to 0 at 8 decimal places "
        "(shares=0.000000004, price=1000000)."
    )
    position = (await service.get_portfolio("default", "My Portfolio")).positions[0]
    assert position.total_cost == Decimal("100")
    assert position.average_cost_basis == Decimal("100")


async def test_remove_position_rejects_a_sale_that_rounds_to_zero_shares(tmp_path):
    service = _service(tmp_path)
    await service.add_position(
        "default", "My Portfolio", "AAPL", Decimal("1"), Decimal("100"), "2026-01-01"
    )

    with pytest.raises(ValueError) as excinfo:
        await service.remove_position(
            "default", "My Portfolio", "AAPL", Decimal("0.000000004")
        )

    assert str(excinfo.value) == (
        "Shares to remove round to 0 at 8 decimal places, got 0.000000004."
    )
    position = (await service.get_portfolio("default", "My Portfolio")).positions[0]
    assert position.shares == Decimal("1")
