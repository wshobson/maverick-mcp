"""Exchange trading calendars. Third layer: imports nothing from this domain."""

from dataclasses import dataclass
from datetime import date, datetime, tzinfo
from functools import lru_cache
from typing import Any, cast

import pandas as pd

_CALENDAR_BY_SUFFIX = {
    "L": "LSE",
    "T": "JPX",
    "TO": "TSX",
    "AX": "ASX",
    "HK": "HKEX",
    "DE": "XETR",
}
# Building one schedule takes about 0.06 s, and a 200-symbol screen asks for
# the same few ranges once per symbol. The size leaves room for a full screen
# universe in which every symbol's stored range differs.
_SCHEDULE_CACHE_SIZE = 256


@dataclass(frozen=True)
class ExchangeCalendar:
    """A real exchange, named so `trading_days` can cache its schedules.

    Only `default_calendar` makes one. A calendar injected into
    `MarketDataService` is some other type, so it is always asked.
    """

    exchange: str
    tz: tzinfo


def _exchange_calendar(exchange: str) -> ExchangeCalendar:
    import pandas_market_calendars as mcal

    return ExchangeCalendar(exchange, mcal.get_calendar(exchange).tz)


def default_calendar(symbol: str) -> ExchangeCalendar:
    """Resolve supported Yahoo exchange suffixes; US/class-share symbols use NYSE."""
    _, separator, suffix = symbol.rpartition(".")
    if not separator or suffix in {"A", "B"}:
        return _exchange_calendar("NYSE")
    if suffix not in _CALENDAR_BY_SUFFIX:
        raise ValueError(
            f"Unsupported daily-history calendar for {symbol} (.{suffix}); "
            "a matching trading calendar is required. Quotes and fundamentals "
            "remain available."
        )
    return _exchange_calendar(_CALENDAR_BY_SUFFIX[suffix])


def to_plain_date(value: Any) -> date:
    """Normalize a calendar-schedule index entry to a tz-naive ``date``."""
    if isinstance(value, pd.Timestamp):
        if value.tzinfo is not None:
            value = value.tz_localize(None)
        return value.date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    # A plain-callable calendar could hand back any date-like value; a real
    # NaT can't occur here (calendar schedules never contain one), so the
    # cast just resolves pandas' broader stub return type.
    return cast(date, pd.Timestamp(value).date())


def _sessions(start: date, end: date, calendar: Any) -> list[date]:
    schedule_fn = getattr(calendar, "schedule", None)
    if schedule_fn is not None:
        schedule = schedule_fn(start_date=start, end_date=end)
        raw_days = list(schedule.index)
    else:
        raw_days = list(calendar(start, end))
    return sorted({to_plain_date(day) for day in raw_days})


@lru_cache(maxsize=_SCHEDULE_CACHE_SIZE)
def _exchange_sessions(exchange: str, start: date, end: date) -> tuple[date, ...]:
    """One real exchange's sessions in `[start, end]`, built once per range.

    The key holds both dates, so a request that ends on a later day is a new
    entry: a long-running server never reuses yesterday's range for today.
    Worker threads call this together. `lru_cache` is safe for that; two
    threads may both build a missing entry, each with its own calendar
    object, and store the same value. The value is a tuple, so no caller can
    change it.
    """
    import pandas_market_calendars as mcal

    return tuple(_sessions(start, end, mcal.get_calendar(exchange)))


def trading_days(start: date, end: date, calendar: Any) -> list[date]:
    """Resolve exchange trading days in `[start, end]` via the chosen calendar.

    Accepts an `ExchangeCalendar` (a real exchange, whose schedules are
    cached), an object exposing `schedule(start_date, end_date) ->
    DataFrame` (the real pandas-market-calendars shape, and its fakes), or a
    plain callable returning an iterable of trading days.
    """
    if isinstance(calendar, ExchangeCalendar):
        return list(_exchange_sessions(calendar.exchange, start, end))
    return _sessions(start, end, calendar)


def reset_calendar_cache() -> None:
    """Clear the cached exchange schedules (for tests)."""
    _exchange_sessions.cache_clear()
