"""Yahoo's company data: options, earnings, news, statements, insider trades,
SEC filings, and analyst ratings.

One layer above `fetchers.py`, whose `YFinanceFetcher` supplies the circuit
breaker and retries. Each `_fetch_*` runs in a worker thread and returns plain
JSON-safe data, or an empty value when Yahoo has nothing for the symbol.
"""

import math
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, date, datetime
from typing import Any

import numpy as np
import pandas as pd

from maverick.market_data.fetchers import YFinanceFetcher

SUMMARY_MAX_CHARS = 300

# Covers 25 past results even with the duplicate and future rows Yahoo mixes in.
_EARNINGS_DATE_ROWS = 40

_ESTIMATE_COLUMNS = {
    "average": "avg",
    "low": "low",
    "high": "high",
    "growth": "growth",
    "analysts": "numberOfAnalysts",
}

_STATEMENT_ATTRIBUTES = {
    ("income", "annual"): "income_stmt",
    ("income", "quarterly"): "quarterly_income_stmt",
    ("balance", "annual"): "balance_sheet",
    ("balance", "quarterly"): "quarterly_balance_sheet",
    ("cashflow", "annual"): "cashflow",
    ("cashflow", "quarterly"): "quarterly_cashflow",
}

_raise_yahoo_errors: ContextVar[bool] = ContextVar("raise_yahoo_errors", default=False)


class _HideExceptions:
    """yfinance's `hide_exceptions` switch, on except inside `_live_yahoo`.

    The switch is one global that yfinance only tests for truth. Reading a
    context variable instead lets one thread turn it off while price history,
    which relies on the default, runs in another.
    """

    def __bool__(self) -> bool:
        return not _raise_yahoo_errors.get()


@contextmanager
def _live_yahoo() -> Generator[Any]:
    """yfinance with real errors and fresh responses.

    By default it returns an empty result for a server error or a rate limit,
    which reads as "this company has no data". It also keeps some responses
    (search news, statements, earnings dates) until the process ends.
    """
    import yfinance as yf
    from yfinance.data import YfData

    yf.config.debug.hide_exceptions = _HideExceptions()
    YfData.cache_get.cache_clear()
    token = _raise_yahoo_errors.set(True)
    try:
        yield yf
    finally:
        _raise_yahoo_errors.reset(token)


def _unless_missing(read: Callable[[], Any]) -> Any:
    """`read()`, or None on a 404, which is how Yahoo says it has no such data."""
    try:
        return read()
    except Exception as exc:
        if getattr(getattr(exc, "response", None), "status_code", None) == 404:
            return None
        raise


class _StatusChecked:
    """yfinance's HTTP client, except that a failed request raises.

    yfinance reads options and earnings dates without looking at the HTTP
    status, so a server error with a readable body would pass for "no data".
    """

    def __init__(self, data: Any) -> None:
        self._data = data

    def __getattr__(self, name: str) -> Any:
        return getattr(self._data, name)

    def get(self, *args: Any, **kwargs: Any) -> Any:
        response = self._data.get(*args, **kwargs)
        response.raise_for_status()
        return response

    def cache_get(self, *args: Any, **kwargs: Any) -> Any:
        response = self._data.cache_get(*args, **kwargs)
        response.raise_for_status()
        return response


def _checked_ticker(yf: Any, symbol: str) -> Any:
    ticker = yf.Ticker(symbol)
    ticker._data = _StatusChecked(ticker._data)
    return ticker


class _MissingIsEmpty:
    """yfinance's HTTP client, except that JSON for a 404 is None.

    `Ticker.info` joins two requests, a company summary and a quote, and treats
    None as "nothing from this one". Any other failed request still raises.
    """

    def __init__(self, data: Any) -> None:
        self._data = data

    def __getattr__(self, name: str) -> Any:
        return getattr(self._data, name)

    def get_raw_json(self, *args: Any, **kwargs: Any) -> Any:
        return _unless_missing(lambda: self._data.get_raw_json(*args, **kwargs))


def _fetch_info(symbol: str) -> dict[str, Any]:
    """`Ticker.info`, except that a server error raises instead of leaving
    fields out. A 404 on one of its requests still leaves the other's fields,
    because Yahoo has a price but no company summary for some symbols."""
    with _live_yahoo() as yf:
        ticker = yf.Ticker(symbol)
        ticker._quote._data = _MissingIsEmpty(ticker._quote._data)
        return ticker.info


def plain(value: Any) -> Any:
    """`value` as strict JSON can carry it: no NaN, infinity, or library types.

    Dates keep only the day, which is all Yahoo's dates in this module mean.
    """
    if value is None or value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return int(value) if value.is_integer() else value
    if isinstance(value, str):
        printable = "".join(c if c.isprintable() else " " for c in value)
        return " ".join(printable.split()) or None
    if isinstance(value, date):  # also datetime and pandas timestamps
        return value.strftime("%Y-%m-%d")
    return value


def _records(frame: pd.DataFrame, columns: dict[str, str]) -> list[dict[str, Any]]:
    """Rows of `frame` as plain dicts, with `columns` as {new name: column}."""
    return [
        {name: plain(row.get(column)) for name, column in columns.items()}
        for row in frame.to_dict("records")
    ]


def _has_values(row: dict[str, Any], *skip: str) -> bool:
    return any(value for name, value in row.items() if name not in skip)


# -- options ------------------------------------------------------------------

_CONTRACT_COLUMNS = {
    "contract_symbol": "contractSymbol",
    "strike": "strike",
    "last": "lastPrice",
    "bid": "bid",
    "ask": "ask",
    "volume": "volume",
    "open_interest": "openInterest",
    "implied_volatility": "impliedVolatility",
    "in_the_money": "inTheMoney",
}


def _fetch_options(symbol: str, expiration: str | None, today: str) -> dict[str, Any]:
    """The chain for `expiration`, or for the nearest one after `today`.

    SPY has an expiration on most trading days, and a contract has no useful
    Greeks on its last day. Today's is the default only when no later one is
    listed.

    An expiration Yahoo does not list comes back as None, not as yfinance's
    ValueError, so a caller's typo is not retried or counted as an outage.
    """
    with _live_yahoo() as yf:
        ticker = _checked_ticker(yf, symbol)
        expirations = list(_unless_missing(lambda: ticker.options) or ())
        if not expirations:
            return {}
        later = [listed for listed in expirations if listed > today]
        chosen = expiration or (later or expirations)[0]
        if chosen not in expirations:
            return {"expirations": expirations, "expiration": None}
        chain = _unless_missing(lambda: ticker.option_chain(chosen))
        if chain is None:
            return {}
    underlying = chain.underlying or {}
    return {
        "expirations": expirations,
        "expiration": chosen,
        "underlying": {
            "price": plain(underlying.get("regularMarketPrice")),
            "dividend_yield_percent": plain(underlying.get("dividendYield")),
            "market_state": plain(underlying.get("marketState")),
            "currency": plain(underlying.get("currency")),
        },
        "calls": []
        if chain.calls is None
        else _records(chain.calls, _CONTRACT_COLUMNS),
        "puts": [] if chain.puts is None else _records(chain.puts, _CONTRACT_COLUMNS),
    }


# -- earnings -----------------------------------------------------------------


def _estimates_by_period(
    frame: pd.DataFrame | None, prefix: str, year_ago: str
) -> dict[str, dict[str, Any]]:
    """{period: row}. Yahoo sends zeros where no analyst has an estimate."""
    if frame is None or frame.empty:
        return {}
    columns = {**_ESTIMATE_COLUMNS, "year_ago": year_ago}
    rows = _records(frame, {f"{prefix}_{k}": v for k, v in columns.items()})
    return {
        str(period): row if row[f"{prefix}_analysts"] else dict.fromkeys(row)
        for period, row in zip(frame.index, rows, strict=True)
    }


def _first(frame: pd.DataFrame | None, column: str) -> Any:
    if frame is None or frame.empty or column not in frame.columns:
        return None
    return plain(frame[column].iloc[0])


def _past_results(frame: pd.DataFrame | None) -> list[dict[str, Any]]:
    """Reported quarters, newest first. Yahoo mixes in future dates and
    duplicate rows, neither of which has a reported figure."""
    if frame is None or frame.empty:
        return []
    columns = {
        "eps_estimate": "EPS Estimate",
        "eps_reported": "Reported EPS",
        "surprise_percent": "Surprise(%)",
    }
    rows = [
        {"date": day.date().isoformat(), **row}
        for day, row in zip(frame.index, _records(frame, columns), strict=True)
        if row["eps_reported"] is not None
    ]
    return sorted(rows, key=lambda row: row["date"], reverse=True)


def _fetch_earnings(symbol: str) -> dict[str, Any]:
    with _live_yahoo() as yf:
        ticker = _checked_ticker(yf, symbol)
        calendar = _unless_missing(lambda: ticker.calendar) or {}
        eps = _unless_missing(lambda: ticker.earnings_estimate)
        revenue = _unless_missing(lambda: ticker.revenue_estimate)
        dates = _unless_missing(
            lambda: ticker.get_earnings_dates(limit=_EARNINGS_DATE_ROWS)
        )
    eps_rows = _estimates_by_period(eps, "eps", "yearAgoEps")
    revenue_rows = _estimates_by_period(revenue, "revenue", "yearAgoRevenue")
    estimates = [
        {"period": period, **eps_rows.get(period, {}), **revenue_rows.get(period, {})}
        for period in dict.fromkeys([*eps_rows, *revenue_rows])
    ]
    data = {
        "report_dates": [plain(day) for day in calendar.get("Earnings Date") or []],
        "estimates": [row for row in estimates if _has_values(row, "period")],
        "results": _past_results(dates),
    }
    if not any(data.values()):
        return {}
    return data | {
        "report_date_is_estimate": calendar.get("Is Earnings Date Estimate"),
        "eps_currency": _first(eps, "currency"),
        "eps_basis": _first(eps, "methodology"),
        "revenue_currency": _first(revenue, "currency"),
    }


# -- news ---------------------------------------------------------------------


def _web_url(value: Any) -> str | None:
    url = plain(value)
    return url if url and url.startswith(("https://", "http://")) else None


def _ticker_article(item: dict[str, Any]) -> dict[str, Any]:
    content = item.get("content") or {}
    link = content.get("clickThroughUrl") or content.get("canonicalUrl") or {}
    return {
        "title": plain(content.get("title")),
        "source": plain((content.get("provider") or {}).get("displayName")),
        "published": plain(content.get("pubDate")),
        "url": _web_url(link.get("url")),
        "summary": (plain(content.get("summary")) or "")[:SUMMARY_MAX_CHARS] or None,
    }


def _search_article(item: dict[str, Any]) -> dict[str, Any]:
    published = item.get("providerPublishTime")
    return {
        "title": plain(item.get("title")),
        "source": plain(item.get("publisher")),
        "published": datetime.fromtimestamp(published, UTC).isoformat()
        if published
        else None,
        "url": _web_url(item.get("link")),
        "summary": None,
    }


def _fetch_news(symbol: str, count: int) -> dict[str, Any]:
    """Headlines from the ticker's own feed, or from search if it has none.

    The ticker feed returned nothing for every symbol for a time in October
    2026, with no error, while search still worked.
    """
    feed_error: Exception | None = None
    with _live_yahoo() as yf:
        try:
            articles = [_ticker_article(a) for a in yf.Ticker(symbol).get_news(count)]
        except Exception as exc:
            feed_error, articles = exc, []
        if articles:
            return {"source": "yahoo_ticker_news", "articles": articles}
        found = yf.Search(symbol, news_count=count).news
    articles = [
        _search_article(a) for a in found if symbol in (a.get("relatedTickers") or [])
    ]
    if articles:
        return {"source": "yahoo_search", "articles": articles}
    if feed_error is not None:
        raise feed_error
    return {}


# -- financial statements -------------------------------------------------------


def _fetch_statement(symbol: str, statement: str, period: str) -> dict[str, Any]:
    with _live_yahoo() as yf:
        frame = getattr(yf.Ticker(symbol), _STATEMENT_ATTRIBUTES[statement, period])
    if frame is None or frame.empty:
        return {}
    # yfinance lists rows bottom-up, so reverse them to read like a statement.
    return {
        "periods": [plain(day) for day in frame.columns],
        "line_items": {
            str(name): [plain(value) for value in values]
            for name, values in zip(
                reversed(frame.index), reversed(frame.to_numpy()), strict=True
            )
        },
    }


# -- insider trades, filings, ratings -------------------------------------------

_INSIDER_COLUMNS = {
    "date": "Start Date",
    "insider": "Insider",
    "position": "Position",
    "description": "Text",
    "shares": "Shares",
    "value": "Value",
    "ownership": "Ownership",
}
_OWNERSHIP = {"D": "direct", "I": "indirect"}

_RECOMMENDATION_COLUMNS = {
    "strong_buy": "strongBuy",
    "buy": "buy",
    "hold": "hold",
    "sell": "sell",
    "strong_sell": "strongSell",
}


def _fetch_insider_trades(symbol: str) -> list[dict[str, Any]]:
    with _live_yahoo() as yf:
        frame = _unless_missing(lambda: yf.Ticker(symbol).insider_transactions)
    if frame is None or frame.empty:
        return []
    rows = _records(frame, _INSIDER_COLUMNS)
    for row in rows:
        row["ownership"] = _OWNERSHIP.get(row["ownership"], row["ownership"])
    return rows


def _fetch_filings(symbol: str) -> list[dict[str, Any]]:
    with _live_yahoo() as yf:
        filings = _unless_missing(lambda: yf.Ticker(symbol).sec_filings)
    return [
        {
            "date": plain(filing.get("date")),
            "type": plain(filing.get("type")),
            "title": plain(filing.get("title")),
            "url": _web_url(filing.get("edgarUrl")),
            "document_url": _web_url(
                (filing.get("exhibits") or {}).get(filing.get("type"))
            ),
        }
        for filing in filings or []
    ]


def _fetch_ratings(symbol: str) -> dict[str, Any]:
    with _live_yahoo() as yf:
        ticker = yf.Ticker(symbol)
        targets = _unless_missing(lambda: ticker.analyst_price_targets) or {}
        trend = _unless_missing(lambda: ticker.recommendations)
    targets = {name: plain(value) for name, value in targets.items()}
    counts = []
    if trend is not None and not trend.empty:
        for period, row in zip(
            trend["period"], _records(trend, _RECOMMENDATION_COLUMNS), strict=True
        ):
            if _has_values(row):
                months_ago = abs(int(str(period).removesuffix("m")))
                counts.append({"months_ago": months_ago, **row})
    # With no coverage, Yahoo still returns the stock's own current price.
    has_targets = _has_values(targets, "current")
    if not has_targets and not counts:
        return {}
    return {
        "price_targets": targets if has_targets else None,
        "recommendations": counts,
    }


class CompanyFetcher:
    """Async company reads through a `YFinanceFetcher`'s breaker and retries."""

    def __init__(self, yf: YFinanceFetcher) -> None:
        self._yf = yf

    async def info(self, symbol: str) -> dict[str, Any]:
        return await self._yf.info(symbol, _fetch_info)

    async def options(
        self, symbol: str, expiration: str | None, today: str
    ) -> dict[str, Any]:
        return await self._yf.call(_fetch_options, symbol, expiration, today)

    async def earnings(self, symbol: str) -> dict[str, Any]:
        return await self._yf.call(_fetch_earnings, symbol)

    async def news(self, symbol: str, count: int) -> dict[str, Any]:
        return await self._yf.call(_fetch_news, symbol, count)

    async def statement(
        self, symbol: str, statement: str, period: str
    ) -> dict[str, Any]:
        return await self._yf.call(_fetch_statement, symbol, statement, period)

    async def insider_trades(self, symbol: str) -> list[dict[str, Any]]:
        return await self._yf.call(_fetch_insider_trades, symbol)

    async def filings(self, symbol: str) -> list[dict[str, Any]]:
        return await self._yf.call(_fetch_filings, symbol)

    async def ratings(self, symbol: str) -> dict[str, Any]:
        return await self._yf.call(_fetch_ratings, symbol)
