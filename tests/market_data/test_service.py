"""Tests for maverick.market_data.service."""

import json
import math
import sqlite3
from datetime import date, timedelta

import pandas as pd
import pytest
from sqlalchemy.orm import sessionmaker

from maverick.market_data.data import METADATA, write_price_bars
from maverick.market_data.fetchers import MoverFetcher, YFinanceFetcher
from maverick.market_data.service import MarketDataService
from maverick.market_data.types import IndexQuote
from maverick.platform.cache import Cache, generate_cache_key
from maverick.platform.config import CacheSettings, DatabaseSettings
from maverick.platform.db import (
    create_engine_from_settings,
    ensure_schema,
    session_scope,
)


def _engine(tmp_path):
    settings = DatabaseSettings(
        url=f"sqlite:///{tmp_path}/service.db", use_pooling=True
    )
    engine = create_engine_from_settings(settings)
    ensure_schema(engine, METADATA)
    return engine


def _cache(tmp_path):
    return Cache(settings=CacheSettings(sqlite_path=str(tmp_path / "cache.db")))


def _bars(dates, start_value: float = 100.0) -> pd.DataFrame:
    index = pd.DatetimeIndex(dates, name="Date")
    n = len(index)
    return pd.DataFrame(
        {
            "Open": [start_value + i for i in range(n)],
            "High": [start_value + i + 1.0 for i in range(n)],
            "Low": [start_value + i - 1.0 for i in range(n)],
            "Close": [start_value + i + 0.5 for i in range(n)],
            "Volume": [1_000_000 + i for i in range(n)],
        },
        index=index,
    )


class _FakeNyseCalendar:
    """Fake calendar matching the pandas-market-calendars `.schedule()` shape."""

    def __init__(self, trading_days: list[date]):
        self._trading_days = trading_days

    def schedule(self, start_date: date, end_date: date) -> pd.DataFrame:
        days = [d for d in self._trading_days if start_date <= d <= end_date]
        return pd.DataFrame(index=pd.DatetimeIndex(days))


def _weekday_calendar(start: date, end: date) -> _FakeNyseCalendar:
    """A fake NYSE calendar treating every Mon-Fri in `[start, end]` as a trading day."""
    days = []
    cursor = start
    while cursor <= end:
        if cursor.weekday() < 5:
            days.append(cursor)
        cursor += timedelta(days=1)
    return _FakeNyseCalendar(days)


# ---------------------------------------------------------------------------
# get_price_history: trading-day smart cache
# ---------------------------------------------------------------------------


async def test_trading_day_cache_refreshes_full_union_then_serves_from_db(
    tmp_path,
):
    engine = _engine(tmp_path)
    monday, tuesday, wednesday, thursday, friday = (
        date(2026, 7, 13 + i) for i in range(5)
    )

    with session_scope(sessionmaker(bind=engine)) as session:
        write_price_bars(session, "AAPL", _bars([monday, tuesday, wednesday]))

    history_calls: list[tuple[str, date, date]] = []
    available = _bars([monday, tuesday, wednesday, thursday, friday], start_value=200.0)

    def fake_history(symbol, start, end, interval="1d"):
        # Honor yfinance's contract: `end` is exclusive, so only bars with
        # date >= start and date < end come back. This is what proves the
        # fetch-window fix -- pre-fix (end == friday, not friday + 1 day)
        # this would drop Friday and the test would fail with a 4-row frame.
        history_calls.append((symbol, start, end))
        mask = (available.index.date >= start) & (available.index.date < end)  # ty: ignore[missing-attribute]  # pandas builds .date at runtime
        return available.loc[mask]

    service = MarketDataService(
        engine,
        _cache(tmp_path),
        YFinanceFetcher(history_fn=fake_history),
        MoverFetcher(),
        calendar=_weekday_calendar(monday, friday),
    )

    result = await service.get_price_history("AAPL", monday, friday)

    assert len(result) == 5
    assert len(history_calls) == 1
    _, called_start, called_end = history_calls[0]
    assert called_start == monday
    assert called_end == friday + timedelta(days=1)

    # Second identical request is fully served from the DB: no new fetch.
    result_again = await service.get_price_history("AAPL", monday, friday)
    assert len(result_again) == 5
    assert len(history_calls) == 1


async def test_weekend_range_refreshes_legacy_bars_then_skips_holiday_gaps(tmp_path):
    engine = _engine(tmp_path)
    monday = date(2026, 7, 6)
    sunday = date(2026, 7, 12)
    weekdays = [monday + timedelta(days=i) for i in range(5)]

    with session_scope(sessionmaker(bind=engine)) as session:
        write_price_bars(session, "MSFT", _bars(weekdays))

    history_calls: list[tuple[str, date, date]] = []

    def fake_history(symbol, start, end, interval="1d"):
        history_calls.append((symbol, start, end))
        return _bars(weekdays)

    service = MarketDataService(
        engine,
        _cache(tmp_path),
        YFinanceFetcher(history_fn=fake_history),
        MoverFetcher(),
        calendar=_weekday_calendar(monday, sunday),
    )

    result = await service.get_price_history("MSFT", monday, sunday)

    assert history_calls == [("MSFT", monday, weekdays[-1] + timedelta(days=1))]
    assert len(result) == 5
    again = await service.get_price_history("MSFT", monday, sunday)
    assert len(again) == 5
    assert len(history_calls) == 1


async def test_price_history_respects_plain_callable_calendar(tmp_path):
    """The injectable `calendar` may also be a plain callable (not a
    `.schedule()`-object) returning an iterable of trading days -- the
    brief's other documented shape. The smart-cache algorithm must behave
    identically either way."""
    engine = _engine(tmp_path)
    monday, tuesday, wednesday, thursday, friday = (
        date(2026, 7, 13 + i) for i in range(5)
    )

    with session_scope(sessionmaker(bind=engine)) as session:
        write_price_bars(session, "GOOG", _bars([monday, tuesday, wednesday]))

    history_calls: list[tuple[str, date, date]] = []
    available = _bars([monday, tuesday, wednesday, thursday, friday], start_value=300.0)

    def fake_history(symbol, start, end, interval="1d"):
        # Honor yfinance's exclusive-`end` contract -- see the analogous
        # comment in test_trading_day_cache_fetches_only_missing_span_
        # then_serves_from_db above.
        history_calls.append((symbol, start, end))
        mask = (available.index.date >= start) & (available.index.date < end)  # ty: ignore[missing-attribute]  # pandas builds .date at runtime
        return available.loc[mask]

    def callable_calendar(start: date, end: date) -> list[date]:
        days = []
        cursor = start
        while cursor <= end:
            if cursor.weekday() < 5:
                days.append(cursor)
            cursor += timedelta(days=1)
        return days

    service = MarketDataService(
        engine,
        _cache(tmp_path),
        YFinanceFetcher(history_fn=fake_history),
        MoverFetcher(),
        calendar=callable_calendar,
    )

    result = await service.get_price_history("GOOG", monday, friday)

    assert len(result) == 5
    assert len(history_calls) == 1
    _, called_start, called_end = history_calls[0]
    assert called_start == monday
    assert called_end == friday + timedelta(days=1)


# ---------------------------------------------------------------------------
# get_quote: TTL cache
# ---------------------------------------------------------------------------


async def test_get_quote_caches_and_calls_yf_info_once(tmp_path):
    engine = _engine(tmp_path)
    info_calls: list[str] = []

    def fake_info(symbol):
        info_calls.append(symbol)
        return {"currentPrice": 190.5, "previousClose": 188.0, "volume": 55_000_000}

    service = MarketDataService(
        engine,
        _cache(tmp_path),
        YFinanceFetcher(info_fn=fake_info),
        MoverFetcher(),
    )

    first = await service.get_quote("aapl")
    second = await service.get_quote("AAPL")

    assert first.symbol == "AAPL"
    assert first.price == 190.5
    assert first.change == pytest.approx(2.5)
    assert second.price == 190.5
    assert info_calls == ["AAPL"]


@pytest.mark.parametrize(
    "info",
    [
        {"quoteType": "NONE", "language": "en-US"},
        {"currentPrice": None, "regularMarketPrice": None, "previousClose": 54.2},
        {"currentPrice": 0, "regularMarketPrice": 0.0, "previousClose": 54.2},
    ],
    ids=["missing", "none", "zero"],
)
async def test_get_quote_without_a_price_raises_and_caches_nothing(tmp_path, info):
    """Eval q02: delisted TWTR came back as a success with price 0."""
    cache = _cache(tmp_path)
    service = MarketDataService(
        _engine(tmp_path),
        cache,
        YFinanceFetcher(info_fn=lambda symbol: info),
        MoverFetcher(),
    )

    with pytest.raises(
        ValueError, match="No quote data for TWTR.*delisted or not a valid ticker"
    ):
        await service.get_quote("twtr")

    assert await cache.exists(generate_cache_key("md_quote", symbol="TWTR")) is False


async def test_get_quote_for_class_share_symbol_keeps_the_dotted_symbol(tmp_path):
    def fake_info(symbol):
        if symbol == "BRK-B":
            return {"currentPrice": 505.48, "previousClose": 500.0, "volume": 1_000}
        return {"quoteType": "NONE", "language": "en-US"}

    service = MarketDataService(
        _engine(tmp_path),
        _cache(tmp_path),
        YFinanceFetcher(info_fn=fake_info),
        MoverFetcher(),
    )

    quote = await service.get_quote("brk.b")

    assert quote.symbol == "BRK.B"
    assert quote.price == 505.48


async def test_price_history_for_class_share_symbol_uses_dash_spelling(tmp_path):
    """Eval b05: Yahoo has bars for `BRK-B` but none for `BRK.B`."""
    monday, friday = date(2026, 7, 13), date(2026, 7, 17)
    history_calls: list[str] = []

    def fake_history(symbol, start, end, interval="1d"):
        history_calls.append(symbol)
        if symbol == "BRK-B":
            return _bars([monday + timedelta(days=i) for i in range(5)])
        return pd.DataFrame()

    service = MarketDataService(
        _engine(tmp_path),
        _cache(tmp_path),
        YFinanceFetcher(history_fn=fake_history),
        MoverFetcher(),
        calendar=_weekday_calendar(monday, friday),
    )

    result = await service.get_price_history("brk.b", monday, friday)

    assert len(result) == 5
    assert history_calls == ["BRK.B", "BRK-B"]

    # Stored under the symbol the caller typed, so the next call hits the DB.
    again = await service.get_price_history("BRK.B", monday, friday)
    assert len(again) == 5
    assert history_calls == ["BRK.B", "BRK-B"]


# ---------------------------------------------------------------------------
# get_fundamentals
# ---------------------------------------------------------------------------


async def test_get_fundamentals_maps_info_fields(tmp_path):
    engine = _engine(tmp_path)

    def fake_info(symbol):
        return {
            "longName": "Apple Inc.",
            "sector": "Technology",
            "industry": "Consumer Electronics",
            "website": "https://apple.com",
            "longBusinessSummary": "Makes phones.",
            "currentPrice": 190.5,
            "marketCap": 3_000_000_000_000,
            "enterpriseValue": 3_100_000_000_000,
            "sharesOutstanding": 15_000_000_000,
            "floatShares": 14_900_000_000,
            "trailingPE": 30.0,
            "forwardPE": 28.0,
            "pegRatio": 2.0,
            "priceToBook": 40.0,
            "priceToSalesTrailing12Months": 8.0,
            "totalRevenue": 400_000_000_000,
            "profitMargins": 0.25,
            "operatingMargins": 0.30,
            "returnOnEquity": 1.5,
            "returnOnAssets": 0.3,
            "averageVolume": 50_000_000,
            "averageVolume10days": 55_000_000,
            "beta": 1.2,
            "fiftyTwoWeekHigh": 200.0,
            "fiftyTwoWeekLow": 150.0,
        }

    service = MarketDataService(
        engine, _cache(tmp_path), YFinanceFetcher(info_fn=fake_info), MoverFetcher()
    )

    fundamentals = await service.get_fundamentals("aapl")

    assert fundamentals.symbol == "AAPL"
    assert fundamentals.company.name == "Apple Inc."
    assert fundamentals.company.sector == "Technology"
    assert fundamentals.company.industry == "Consumer Electronics"
    assert fundamentals.company.website == "https://apple.com"
    assert fundamentals.company.description == "Makes phones."
    assert fundamentals.market_data.current_price == 190.5
    assert fundamentals.market_data.market_cap == 3_000_000_000_000
    assert fundamentals.market_data.enterprise_value == 3_100_000_000_000
    assert fundamentals.market_data.shares_outstanding == 15_000_000_000
    assert fundamentals.market_data.float_shares == 14_900_000_000
    assert fundamentals.valuation["pe_ratio"] == 30.0
    assert fundamentals.valuation["forward_pe"] == 28.0
    assert fundamentals.financials["revenue"] == 400_000_000_000
    assert fundamentals.financials["roe"] == 1.5
    assert fundamentals.trading.avg_volume == 50_000_000
    assert fundamentals.trading.beta == 1.2
    assert fundamentals.trading.week_52_high == 200.0
    assert fundamentals.trading.week_52_low == 150.0


async def test_get_fundamentals_missing_keys_map_to_none(tmp_path):
    engine = _engine(tmp_path)
    service = MarketDataService(
        engine,
        _cache(tmp_path),
        YFinanceFetcher(info_fn=lambda symbol: {}),
        MoverFetcher(),
    )

    fundamentals = await service.get_fundamentals("ZZZZ")

    assert fundamentals.symbol == "ZZZZ"
    assert fundamentals.company.name is None
    assert fundamentals.company.sector is None
    assert fundamentals.company.industry is None
    assert fundamentals.company.website is None
    assert fundamentals.company.description is None
    assert fundamentals.market_data.current_price is None
    assert fundamentals.market_data.market_cap is None
    assert fundamentals.valuation["pe_ratio"] is None
    assert fundamentals.financials["revenue"] is None
    assert fundamentals.trading.beta is None
    assert fundamentals.trading.week_52_high is None


# ---------------------------------------------------------------------------
# get_market_overview: VIX correctness (anti-regression)
# ---------------------------------------------------------------------------


async def test_market_overview_reads_vix_explicitly_and_reports_high_fear(tmp_path):
    engine = _engine(tmp_path)
    service = MarketDataService(
        engine,
        _cache(tmp_path),
        YFinanceFetcher(download_fn=lambda symbols, period="1d": {}),
        MoverFetcher(),
    )

    async def fake_indices_summary() -> dict[str, IndexQuote]:
        return {
            "^GSPC": IndexQuote(
                name="S&P 500",
                symbol="^GSPC",
                price=6100.0,
                change=5.0,
                change_percent=0.1,
            ),
            "^VIX": IndexQuote(
                name="VIX",
                symbol="^VIX",
                price=32.0,
                change=1.68,
                change_percent=-5.0,
            ),
        }

    service.get_indices_summary = fake_indices_summary

    # See the comment in `test_get_market_overview_second_call_served_from_
    # cache` below: `md_market_overview` has no per-test salt, so clear it
    # first to avoid reading a stale entry left by another test when the
    # cache is Redis-backed (process-wide, not `tmp_path`-scoped).
    await service.clear_cache()

    overview = await service.get_market_overview()

    assert overview.volatility.vix == 32.0
    assert overview.volatility.vix_change_percent == -5.0
    assert overview.volatility.fear_level == "high"


async def test_get_market_overview_second_call_served_from_cache(tmp_path):
    """Mirrors `test_get_quote_caches_and_calls_yf_info_once`: a second call
    within the TTL must not re-invoke any of the underlying fetchers."""
    engine = _engine(tmp_path)
    service = MarketDataService(
        engine, _cache(tmp_path), YFinanceFetcher(), MoverFetcher()
    )

    call_counts = {"indices": 0, "sectors": 0, "movers": 0}

    async def fake_indices_summary() -> dict[str, IndexQuote]:
        call_counts["indices"] += 1
        return {
            "^VIX": IndexQuote(
                name="VIX", symbol="^VIX", price=15.0, change=0.1, change_percent=0.5
            )
        }

    async def fake_sector_performance() -> dict[str, float]:
        call_counts["sectors"] += 1
        return {"Technology": 1.0}

    async def fake_movers(kind: str, limit: int) -> list:
        call_counts["movers"] += 1
        return []

    service.get_indices_summary = fake_indices_summary
    service.get_sector_performance = fake_sector_performance
    service.get_movers = fake_movers

    # `md_market_overview` is a single global cache key with no per-test
    # salt: `Cache` resolves its backend from process-wide platform
    # settings (real Redis when `REDIS_HOST` is configured, e.g. via a
    # local `.env`), not from `tmp_path`, so a Redis-backed run is *not*
    # isolated per test the way the SQLite tier is. Clear first so this
    # test's "first call populates, second call is cached" assertion holds
    # regardless of what an earlier test in this session already cached.
    await service.clear_cache()

    first = await service.get_market_overview()
    calls_after_first_call = dict(call_counts)
    assert calls_after_first_call["indices"] == 1
    assert calls_after_first_call["sectors"] == 1
    assert calls_after_first_call["movers"] == 2  # gainers + losers

    second = await service.get_market_overview()

    assert call_counts == calls_after_first_call
    assert second.volatility.vix == first.volatility.vix


def _closes(*values: float) -> pd.DataFrame:
    """A batch-download frame: every symbol shares the dates, gaps are NaN."""
    index = pd.bdate_range("2026-12-18", periods=len(values), name="Date")
    return pd.DataFrame({"Close": values, "Volume": math.nan}, index=index)


async def test_market_overview_uses_the_last_two_valid_closes(tmp_path):
    """Yahoo leaves a NaN row for a symbol that has no bar on a shared date."""
    nan = math.nan
    frames = {
        "^GSPC": _closes(90.0, 100.0, nan, 102.0),
        # A symbol with every bar compares the last two, not the whole window.
        "^VIX": _closes(40.0, 30.0, 20.0, 21.0),
        # The newest row can be the empty one.
        "^DJI": _closes(200.0, 210.0, nan, nan),
        # One valid close gives no change to report.
        "^IXIC": _closes(nan, nan, nan, 50.0),
        "XLK": _closes(80.0, 100.0, nan, 99.0),
        "XLF": _closes(nan, nan, nan, nan),
    }
    service = MarketDataService(
        _engine(tmp_path),
        _cache(tmp_path),
        YFinanceFetcher(
            download_fn=lambda symbols, period="1d": {
                s: frames[s] for s in symbols if s in frames
            }
        ),
        MoverFetcher(
            finviz_fn=lambda kind, limit: [
                {
                    "symbol": "GAP",
                    "price": 10.0,
                    "change": nan,
                    "change_percent": 6.0,
                    "volume": nan,
                }
            ]
        ),
    )
    await service.clear_cache()

    overview = await service.get_market_overview()

    assert {s: (q.price, q.change) for s, q in overview.indices.items()} == {
        "^GSPC": (102.0, 2.0),
        "^VIX": (21.0, 1.0),
        "^DJI": (210.0, 10.0),
    }
    assert overview.sectors == {"Technology": -1.0}
    assert overview.top_gainers[0].change == 0.0
    assert overview.top_gainers[0].volume == 0
    json.dumps(overview.model_dump(), allow_nan=False)
    # The cache holds the same finite numbers.
    assert await service.get_market_overview() == overview


# ---------------------------------------------------------------------------
# get_movers
# ---------------------------------------------------------------------------


async def test_get_movers_maps_dicts_to_mover_models(tmp_path):
    engine = _engine(tmp_path)
    finviz_calls: list[tuple[str, int]] = []

    def fake_finviz(kind, limit):
        finviz_calls.append((kind, limit))
        return [
            {
                "symbol": "XYZ",
                "price": 10.0,
                "change": 2.0,
                "change_percent": 25.0,
                "volume": 1_000_000,
            }
        ]

    movers = MoverFetcher(finviz_fn=fake_finviz)
    service = MarketDataService(engine, _cache(tmp_path), YFinanceFetcher(), movers)

    result = await service.get_movers("gainers", 5)

    assert len(result) == 1
    mover = result[0]
    assert mover.symbol == "XYZ"
    assert mover.price == 10.0
    assert mover.change == 2.0
    assert mover.change_percent == 25.0
    assert mover.volume == 1_000_000
    assert finviz_calls == [("gainers", 5)]


async def test_get_large_cap_symbols_asks_the_fetcher_for_the_limit(tmp_path):
    limits: list[int] = []

    def fake_large_caps(limit):
        limits.append(limit)
        return ["AAPL", "MSFT"]

    service = MarketDataService(
        _engine(tmp_path),
        _cache(tmp_path),
        YFinanceFetcher(large_caps_fn=fake_large_caps),
        MoverFetcher(),
    )

    assert await service.get_large_cap_symbols(150) == ["AAPL", "MSFT"]
    assert limits == [150]


async def test_get_movers_unknown_kind_raises_value_error(tmp_path):
    engine = _engine(tmp_path)
    service = MarketDataService(
        engine, _cache(tmp_path), YFinanceFetcher(), MoverFetcher()
    )

    with pytest.raises(ValueError):
        await service.get_movers("bogus", 5)


# ---------------------------------------------------------------------------
# clear_cache
# ---------------------------------------------------------------------------


async def test_clear_cache_reports_a_store_that_could_not_be_cleared(
    tmp_path, monkeypatch
):
    """The old quote would come back from that store, so this is no success."""
    cache = _cache(tmp_path)
    service = MarketDataService(
        _engine(tmp_path), cache, YFinanceFetcher(), MoverFetcher()
    )
    await cache.set(generate_cache_key("md_quote", symbol="AAPL"), {"price": 1})

    async def _locked(*args):
        raise sqlite3.OperationalError("database is locked")

    for name in ("delete", "delete_pattern"):
        monkeypatch.setattr(cache._tiers[-1], name, _locked)

    with pytest.raises(sqlite3.OperationalError):
        await service.clear_cache("AAPL")


async def test_clear_cache_takes_a_wildcard_as_a_plain_character(tmp_path):
    cache = _cache(tmp_path)
    service = MarketDataService(
        _engine(tmp_path), cache, YFinanceFetcher(), MoverFetcher()
    )
    await cache.set(generate_cache_key("md_quote", symbol="AAPL"), {"price": 1})

    assert await service.clear_cache("*") == 0
    assert await service.clear_cache("AAP?") == 0
    assert await service.clear_cache("AAPL") == 1


async def test_clear_cache_with_ticker_removes_only_that_symbols_quote(tmp_path):
    engine = _engine(tmp_path)
    cache = _cache(tmp_path)
    info_by_symbol = {
        "AAPL": {"currentPrice": 190.5, "previousClose": 188.0, "volume": 1_000},
        "MSFT": {"currentPrice": 300.0, "previousClose": 295.0, "volume": 2_000},
    }
    service = MarketDataService(
        engine,
        cache,
        YFinanceFetcher(info_fn=lambda symbol: info_by_symbol[symbol]),
        MoverFetcher(),
    )
    await service.get_quote("AAPL")
    await service.get_quote("MSFT")

    cleared = await service.clear_cache("aapl")

    assert cleared == 1
    assert await cache.exists(generate_cache_key("md_quote", symbol="AAPL")) is False
    assert await cache.exists(generate_cache_key("md_quote", symbol="MSFT")) is True


async def test_clear_cache_leaves_symbols_that_start_with_the_ticker(tmp_path):
    symbols = ["A", "AA", "AAPL", "BRK", "BRK.B"]
    info = {"currentPrice": 10.0, "previousClose": 9.0, "volume": 1}
    cache = _cache(tmp_path)
    service = MarketDataService(
        _engine(tmp_path),
        cache,
        YFinanceFetcher(info_fn=lambda symbol: info),
        MoverFetcher(),
    )
    for symbol in symbols:
        await service.get_quote(symbol)

    async def cached() -> list[str]:
        keys = {s: generate_cache_key("md_quote", symbol=s) for s in symbols}
        return [s for s, key in keys.items() if await cache.exists(key)]

    assert await service.clear_cache("a") == 1
    assert await cached() == ["AA", "AAPL", "BRK", "BRK.B"]
    assert await service.clear_cache("BRK") == 1
    assert await cached() == ["AA", "AAPL", "BRK.B"]
    assert await service.clear_cache("brk.b") == 1
    assert await cached() == ["AA", "AAPL"]
    assert await service.clear_cache("A") == 0


async def test_clear_cache_without_ticker_removes_all_quotes_and_overview(tmp_path):
    engine = _engine(tmp_path)
    cache = _cache(tmp_path)
    info_by_symbol = {
        "AAPL": {"currentPrice": 190.5, "previousClose": 188.0, "volume": 1_000},
        "MSFT": {"currentPrice": 300.0, "previousClose": 295.0, "volume": 2_000},
    }
    service = MarketDataService(
        engine,
        cache,
        YFinanceFetcher(info_fn=lambda symbol: info_by_symbol[symbol]),
        MoverFetcher(),
    )
    await service.get_quote("AAPL")
    await service.get_quote("MSFT")
    await cache.set(
        generate_cache_key("md_market_overview"), {"fake": "overview"}, ttl=60
    )

    cleared = await service.clear_cache()

    assert cleared == 3
    assert await cache.exists(generate_cache_key("md_quote", symbol="AAPL")) is False
    assert await cache.exists(generate_cache_key("md_quote", symbol="MSFT")) is False
    assert await cache.exists(generate_cache_key("md_market_overview")) is False
