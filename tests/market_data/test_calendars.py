"""Tests for maverick.market_data.calendars."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_market_calendars as mcal
import pytest

from maverick.market_data import calendars
from maverick.market_data.calendars import (
    default_calendar,
    to_plain_date,
    trading_days,
)
from maverick.market_data.service import MarketDataService
from maverick.platform.config import DatabaseSettings
from maverick.platform.db import create_engine_from_settings

MONDAY = date(2026, 7, 13)
FRIDAY = date(2026, 7, 17)
WEEK = [MONDAY + timedelta(days=i) for i in range(5)]


class _CountingCalendar:
    """Weekday sessions in the pandas-market-calendars `.schedule()` shape."""

    tz = ZoneInfo("America/New_York")

    def __init__(self, name: str = "FAKE") -> None:
        self.name = name
        self.calls: list[tuple[date, date]] = []

    def schedule(self, start_date: date, end_date: date) -> pd.DataFrame:
        self.calls.append((start_date, end_date))
        return pd.DataFrame(index=pd.date_range(start_date, end_date, freq="B"))


@pytest.fixture
def exchanges(monkeypatch):
    """Replace the real exchange calendars with one counting fake per exchange."""
    built: dict[str, _CountingCalendar] = {}

    def get_calendar(name: str) -> _CountingCalendar:
        return built.setdefault(name, _CountingCalendar(name))

    monkeypatch.setattr(mcal, "get_calendar", get_calendar)
    return built


def _schedule_builds(exchanges: dict[str, _CountingCalendar]) -> int:
    return sum(len(calendar.calls) for calendar in exchanges.values())


# ---------------------------------------------------------------------------
# default_calendar: the exchange for a symbol
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("symbol", "exchange"),
    [
        ("AAPL", "NYSE"),
        ("BRK.B", "NYSE"),
        ("BRK-B", "NYSE"),
        ("VOD.L", "LSE"),
        ("7203.T", "JPX"),
        ("SHOP.TO", "TSX"),
        ("BHP.AX", "ASX"),
        ("0700.HK", "HKEX"),
        ("SAP.DE", "XETR"),
    ],
)
def test_default_calendar_names_the_exchange_and_its_timezone(symbol, exchange):
    calendar = default_calendar(symbol)

    assert calendar.exchange == exchange
    assert calendar.tz == mcal.get_calendar(exchange).tz


def test_default_calendar_rejects_an_exchange_suffix_it_has_no_calendar_for():
    with pytest.raises(ValueError, match=r"Unsupported daily-history calendar"):
        default_calendar("NESN.SW")


# ---------------------------------------------------------------------------
# trading_days: real exchange schedules are built once per range
# ---------------------------------------------------------------------------


def test_real_exchange_sessions_match_the_calendar_library():
    expected = [
        day.date()
        for day in mcal.get_calendar("NYSE")
        .schedule(start_date=date(2026, 6, 29), end_date=date(2026, 7, 10))
        .index
    ]

    result = trading_days(date(2026, 6, 29), date(2026, 7, 10), default_calendar("SPY"))

    assert result == expected
    assert date(2026, 7, 3) not in result  # Independence Day, observed


def test_repeated_lookup_builds_the_schedule_once(exchanges):
    first = trading_days(MONDAY, FRIDAY, default_calendar("AAPL"))
    # Another symbol on the same exchange shares the entry.
    second = trading_days(MONDAY, FRIDAY, default_calendar("MSFT"))

    assert first == second == WEEK
    assert exchanges["NYSE"].calls == [(MONDAY, FRIDAY)]


def test_different_exchanges_do_not_share_an_entry(exchanges):
    trading_days(MONDAY, FRIDAY, default_calendar("AAPL"))
    trading_days(MONDAY, FRIDAY, default_calendar("VOD.L"))
    trading_days(MONDAY, FRIDAY, default_calendar("7203.T"))

    assert {name: len(c.calls) for name, c in exchanges.items()} == {
        "NYSE": 1,
        "LSE": 1,
        "JPX": 1,
    }


def test_different_ranges_do_not_share_an_entry(exchanges):
    calendar = default_calendar("AAPL")

    assert trading_days(MONDAY, FRIDAY, calendar) == WEEK
    assert trading_days(MONDAY, FRIDAY - timedelta(days=1), calendar) == WEEK[:4]
    assert trading_days(MONDAY + timedelta(days=1), FRIDAY, calendar) == WEEK[1:]

    assert len(exchanges["NYSE"].calls) == 3


def test_a_later_end_date_is_a_new_lookup_that_includes_the_new_day(exchanges):
    """A long-running server asks for a later `end` once the date changes."""
    calendar = default_calendar("AAPL")
    thursday = FRIDAY - timedelta(days=1)

    assert trading_days(MONDAY, thursday, calendar)[-1] == thursday
    assert trading_days(MONDAY, FRIDAY, calendar)[-1] == FRIDAY


def test_caller_cannot_change_the_cached_sessions(exchanges):
    calendar = default_calendar("AAPL")
    trading_days(MONDAY, FRIDAY, calendar).clear()

    assert trading_days(MONDAY, FRIDAY, calendar) == WEEK
    assert _schedule_builds(exchanges) == 1


def test_cache_is_bounded(exchanges):
    calendar = default_calendar("AAPL")
    maxsize = calendars._exchange_sessions.cache_info().maxsize
    assert maxsize is not None and maxsize > 0

    for offset in range(maxsize + 10):
        trading_days(MONDAY, MONDAY + timedelta(days=offset), calendar)

    assert calendars._exchange_sessions.cache_info().currsize == maxsize


def test_concurrent_lookups_from_worker_threads_agree():
    """Real NYSE schedules, asked for by many threads at once."""
    calendar = default_calendar("AAPL")
    ranges = [(date(2026, 1, 2), date(2026, 3, 2 + i)) for i in range(4)]
    expected = {
        key: [
            day.date()
            for day in mcal.get_calendar("NYSE")
            .schedule(start_date=key[0], end_date=key[1])
            .index
        ]
        for key in ranges
    }

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(
            pool.map(lambda key: (key, trading_days(*key, calendar)), ranges * 16)
        )

    assert all(days == expected[key] for key, days in results)
    assert calendars._exchange_sessions.cache_info().currsize == len(ranges)


# ---------------------------------------------------------------------------
# trading_days: injected calendars are always asked
# ---------------------------------------------------------------------------


def test_injected_calendar_object_is_called_every_time(exchanges):
    # Named like a real exchange on purpose: the name must not matter.
    injected = _CountingCalendar("NYSE")

    assert trading_days(MONDAY, FRIDAY, injected) == WEEK
    assert trading_days(MONDAY, FRIDAY, injected) == WEEK

    assert injected.calls == [(MONDAY, FRIDAY), (MONDAY, FRIDAY)]
    assert calendars._exchange_sessions.cache_info().currsize == 0


def test_injected_callable_calendar_is_called_every_time():
    calls: list[tuple[date, date]] = []

    def one_session(start: date, end: date) -> list[date]:
        calls.append((start, end))
        return [MONDAY]

    assert trading_days(MONDAY, FRIDAY, one_session) == [MONDAY]
    assert trading_days(MONDAY, FRIDAY, one_session) == [MONDAY]

    assert len(calls) == 2
    assert calendars._exchange_sessions.cache_info().currsize == 0


def test_injected_calendar_does_not_change_what_the_real_exchange_returns(exchanges):
    def one_session(start: date, end: date) -> list[date]:
        return [MONDAY]

    assert trading_days(MONDAY, FRIDAY, one_session) == [MONDAY]
    assert trading_days(MONDAY, FRIDAY, default_calendar("AAPL")) == WEEK
    assert trading_days(MONDAY, FRIDAY, one_session) == [MONDAY]


# ---------------------------------------------------------------------------
# to_plain_date
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        pd.Timestamp("2026-07-13"),
        pd.Timestamp("2026-07-13 09:30", tz="America/New_York"),
        datetime(2026, 7, 13, 9, 30),
        date(2026, 7, 13),
        "2026-07-13",
    ],
)
def test_to_plain_date_accepts_every_calendar_index_shape(value):
    assert to_plain_date(value) == MONDAY


# ---------------------------------------------------------------------------
# MarketDataService with its default calendar
# ---------------------------------------------------------------------------


def _bars(start: date, end: date) -> pd.DataFrame:
    days = pd.date_range(start, end - timedelta(days=1), freq="B", name="Date")
    return pd.DataFrame(
        {"Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.0, "Volume": 1000},
        index=days.as_unit("ns"),
    )


@pytest.fixture
def service(tmp_path):
    engine = create_engine_from_settings(
        DatabaseSettings(url=f"sqlite:///{tmp_path}/calendars.db")
    )
    provider = AsyncMock()
    provider.history.side_effect = lambda symbol, start, end: _bars(start, end)
    now = [datetime(2026, 7, 18, 12, tzinfo=UTC)]  # a Saturday
    instance = MarketDataService(
        engine, AsyncMock(), provider, AsyncMock(), clock=lambda: now[0]
    )
    yield instance, provider, now
    engine.dispose()


async def test_service_builds_one_schedule_per_range_across_symbols(service, exchanges):
    instance, _, _ = service

    await instance.get_price_history("AAPL", MONDAY, FRIDAY)
    builds = _schedule_builds(exchanges)
    for symbol in ("MSFT", "NVDA", "AMZN"):
        frame = await instance.get_price_history(symbol, MONDAY, FRIDAY)
        assert len(frame) == 5

    assert builds >= 1
    assert _schedule_builds(exchanges) == builds


async def test_service_sees_the_new_session_after_the_date_changes(service, exchanges):
    instance, provider, now = service

    frame = await instance.get_price_history("AAPL", MONDAY, None)
    # Saturday: the last session is Friday, and Yahoo's `end` is exclusive.
    assert provider.history.call_args.args[2] == FRIDAY + timedelta(days=1)
    assert frame.index[-1].date() == FRIDAY

    # Monday, after the weekend: the open-ended range now reaches a new day.
    now[0] = datetime(2026, 7, 20, 15, tzinfo=UTC)
    frame = await instance.get_price_history("AAPL", MONDAY, None)

    assert provider.history.call_args.args[2] == date(2026, 7, 21)
    assert frame.index[-1].date() == date(2026, 7, 20)
