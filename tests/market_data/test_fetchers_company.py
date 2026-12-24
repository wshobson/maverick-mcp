"""Tests for maverick.market_data.fetchers_company. No network.

Two kinds of fake. `_FakeTicker` replaces `yfinance.Ticker` with the frames
yfinance 1.9 returned for AAPL, BRK-B and VOD.L on 2026-12-24. The transport
tests run the real yfinance code over canned HTTP responses instead, because
what they check (a server error must not come back as "no data") is decided
inside yfinance.
"""

import json
import threading
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yfinance
from yfinance._http import HTTPError
from yfinance.data import YfData

from maverick.market_data import fetchers_company
from maverick.market_data.fetchers import YFinanceFetcher
from maverick.market_data.fetchers_company import CompanyFetcher

NEW_YORK = "America/New_York"


def _strict_json(value) -> str:
    return json.dumps(value, allow_nan=False)


def _chain_frame(rows) -> pd.DataFrame:
    columns = [
        "contractSymbol",
        "lastTradeDate",
        "strike",
        "lastPrice",
        "bid",
        "ask",
        "change",
        "percentChange",
        "volume",
        "openInterest",
        "impliedVolatility",
        "inTheMoney",
        "contractSize",
        "currency",
    ]
    traded = pd.Timestamp("2026-12-23 17:52:20", tz="UTC")
    return pd.DataFrame(
        [
            (
                sym,
                traded,
                k,
                last,
                bid,
                ask,
                0.2,
                0.5,
                vol,
                oi,
                iv,
                itm,
                "REGULAR",
                "USD",
            )
            for sym, k, last, bid, ask, vol, oi, iv, itm in rows
        ],
        columns=columns,
    )


class _FakeTicker:
    """The attributes `fetchers_company` reads, shaped as yfinance returns them."""

    _data = None

    requested: list[str] = []
    options = ("2026-12-24", "2027-01-08")
    calendar = {
        "Ex-Dividend Date": date(2026, 11, 12),
        "Earnings Date": [date(2027, 1, 28)],
        "Is Earnings Date Estimate": True,
        "Earnings High": 3.18,
    }
    earnings_estimate = pd.DataFrame(
        {
            "avg": [2.91853, 9.43394],
            "low": [2.84, 8.16],
            "high": [3.18, 10.28],
            "yearAgoEps": [2.84, 8.98],
            "numberOfAnalysts": [25, 40],
            "growth": [0.0277, np.nan],
            "currency": ["USD", "USD"],
            "methodology": ["gaap", "gaap"],
        },
        index=pd.Index(["0q", "0y"], name="period"),
    )
    revenue_estimate = pd.DataFrame(
        {
            "avg": [156576228620, 0],
            "low": [155078500000, 0],
            "high": [158132000000, 0],
            "numberOfAnalysts": [23, 0],
            "yearAgoRevenue": [143756000000.0, np.nan],
            "growth": [0.0892, np.nan],
            "currency": ["USD", "USD"],
        },
        index=pd.Index(["0q", "0y"], name="period"),
    )
    income_stmt = pd.DataFrame(
        {
            pd.Timestamp("2026-09-30"): [7.46, 132175000000.0, 478834000000.0],
            pd.Timestamp("2025-09-30"): [np.nan, 112010000000.0, 416161000000.0],
        },
        index=["Diluted EPS", "Net Income", "Total Revenue"],
    )
    quarterly_cashflow = pd.DataFrame()
    insider_transactions = pd.DataFrame(
        {
            "Shares": [2480, 30104],
            "Value": [855699.0, np.nan],
            "URL": ["", ""],
            "Text": ["Sale at price 345.04 per share.", ""],
            "Insider": ["NEWSTEAD JENNIFER", "NEWSTEAD JENNIFER"],
            "Position": ["General Counsel", "Officer"],
            "Transaction": ["", ""],
            "Start Date": pd.to_datetime(["2026-12-22", "2026-12-15"]),
            "Ownership": ["D", "I"],
        }
    )
    analyst_price_targets = {
        "current": 342.43,
        "high": 425.0,
        "low": 250.0,
        "mean": 350.33212,
        "median": 360.0,
    }
    recommendations = pd.DataFrame(
        {
            "period": ["0m", "-1m"],
            "strongBuy": [6, 6],
            "buy": [20, 20],
            "hold": [12, 12],
            "sell": [3, 3],
            "strongSell": [3, 3],
        }
    )
    sec_filings = [
        {
            "date": date(2026, 11, 3),
            "epochDate": 1793664000,
            "type": "10-K",
            "title": "Periodic Financial Reports",
            "edgarUrl": "https://finance.yahoo.com/sec-filing/AAPL/0000320193-26-000026_320193",
            "exhibits": {
                "EX-31.1": "https://cdn.yahoofinance.com/prod/sec-filings/ex311.htm",
                "10-K": "https://cdn.yahoofinance.com/prod/sec-filings/aapl.htm",
            },
            "maxAge": 1,
        },
        {
            "date": date(2026, 11, 2),
            "type": "25-NSE",
            "title": "Removal from listing",
            "edgarUrl": "https://finance.yahoo.com/sec-filing/AAPL/0001354457-26-001062_320193",
            "exhibits": {},
        },
    ]
    articles: list | Exception = []

    def __init__(self, symbol):
        self.requested.append(symbol)

    def option_chain(self, expiration):
        assert expiration in self.options
        return SimpleNamespace(
            calls=_chain_frame(
                [
                    (
                        "AAPL270108C00340000",
                        340.0,
                        9.1,
                        9.0,
                        9.2,
                        31.0,
                        559,
                        0.2279,
                        True,
                    ),
                    (
                        "AAPL270108C00345000",
                        345.0,
                        6.2,
                        0.0,
                        0.0,
                        np.nan,
                        0,
                        0.25,
                        False,
                    ),
                ]
            ),
            puts=_chain_frame(
                [("AAPL270108P00340000", 340.0, 6.0, 5.9, 6.1, 5.0, 12, 0.21, False)]
            ),
            underlying={
                "regularMarketPrice": 342.43,
                "dividendYield": 0.33,
                "marketState": "REGULAR",
                "currency": "USD",
            },
        )

    def get_earnings_dates(self, limit):
        return pd.DataFrame(
            {
                "EPS Estimate": [2.92, 5.13, 1.98],
                "Reported EPS": [np.nan, np.nan, 2.10],
                "Surprise(%)": [np.nan, np.nan, 5.80],
            },
            index=pd.DatetimeIndex(
                [
                    pd.Timestamp("2027-01-28 16:00", tz=NEW_YORK),
                    pd.Timestamp("2026-08-08 16:00", tz=NEW_YORK),
                    pd.Timestamp("2026-11-02 16:00", tz=NEW_YORK),
                ],
                name="Earnings Date",
            ),
        )

    def get_news(self, count):
        if isinstance(self.articles, Exception):
            raise self.articles
        return self.articles[:count]


TICKER_ARTICLE = {
    "id": "e2fab2d9",
    "content": {
        "contentType": "STORY",
        "title": "Exchange-Traded Funds\n Edge\u0007 Higher",
        "summary": "word " * 200,
        "pubDate": "2026-12-24T13:26:45Z",
        "provider": {"displayName": "MT Newswires", "url": "https://mt.example"},
        "canonicalUrl": {"url": "https://mt.example/story"},
        "clickThroughUrl": {"url": "https://finance.yahoo.com/story.html"},
    },
}
SEARCH_ARTICLE = {
    "uuid": "d14ee412",
    "title": "Apple does a thing",
    "publisher": "Insider Monkey",
    "link": "https://finance.yahoo.com/thing.html",
    "providerPublishTime": 1796184227,
    "relatedTickers": ["AAPL"],
}
UNRELATED_ARTICLE = {**SEARCH_ARTICLE, "title": "Other", "relatedTickers": ["MSFT"]}


@pytest.fixture
def ticker(monkeypatch):
    fake = type("Ticker", (_FakeTicker,), {"requested": []})
    monkeypatch.setattr(yfinance, "Ticker", fake)
    return fake


@pytest.fixture
def search(monkeypatch):
    found = SimpleNamespace(news=[SEARCH_ARTICLE, UNRELATED_ARTICLE], queries=[])

    def fake_search(query, **kwargs):
        found.queries.append(query)
        if isinstance(found.news, Exception):
            raise found.news
        return SimpleNamespace(news=found.news)

    monkeypatch.setattr(yfinance, "Search", fake_search)
    return found


@pytest.fixture
def company():
    return CompanyFetcher(YFinanceFetcher())


@pytest.mark.parametrize(
    ("listed", "today", "chosen"),
    [
        (("2026-12-24", "2027-01-08"), "2026-12-24", "2027-01-08"),
        (("2026-12-24", "2027-01-08"), "2026-12-23", "2026-12-24"),
        (("2026-12-24",), "2026-12-24", "2026-12-24"),
    ],
)
async def test_options_default_to_the_nearest_expiration_after_today(
    ticker, company, listed, today, chosen
):
    ticker.options = listed

    data = await company.options("AAPL", None, today)

    assert data["expiration"] == chosen


async def test_options_for_today_when_asked_for_by_date(ticker, company):
    data = await company.options("AAPL", "2026-12-24", "2026-12-24")

    assert data["expiration"] == "2026-12-24"


async def test_options_are_plain_data(ticker, company):
    data = await company.options("AAPL", None, "2026-12-24")

    _strict_json(data)
    assert data["expirations"] == ["2026-12-24", "2027-01-08"]
    assert data["expiration"] == "2027-01-08"
    assert data["underlying"] == {
        "price": 342.43,
        "dividend_yield_percent": 0.33,
        "market_state": "REGULAR",
        "currency": "USD",
    }
    assert data["calls"][0] == {
        "contract_symbol": "AAPL270108C00340000",
        "strike": 340.0,
        "last": 9.1,
        "bid": 9.0,
        "ask": 9.2,
        "volume": 31,
        "open_interest": 559,
        "implied_volatility": 0.2279,
        "in_the_money": True,
    }
    assert data["calls"][1]["volume"] is None
    assert len(data["puts"]) == 1


async def test_options_with_an_unlisted_expiration_is_not_a_provider_failure(
    ticker, company
):
    """yfinance raises for this, which would retry and count toward the breaker."""
    data = await company.options("AAPL", "2027-01-09", "2026-12-24")

    assert data["expiration"] is None
    assert data["expirations"] == ["2026-12-24", "2027-01-08"]
    assert ticker.requested == ["AAPL"]


async def test_options_for_a_symbol_without_any(ticker, company):
    ticker.options = ()

    data = await company.options("VOD.L", None, "2026-12-24")

    assert data == {}


async def test_earnings_combines_dates_estimates_and_results(ticker, company):
    data = await company.earnings("AAPL")

    _strict_json(data)
    assert data["report_dates"] == ["2027-01-28"]
    assert data["report_date_is_estimate"] is True
    assert data["eps_currency"] == "USD"
    assert data["eps_basis"] == "gaap"
    assert data["revenue_currency"] == "USD"
    quarter, year = data["estimates"]
    assert quarter == {
        "period": "0q",
        "eps_average": 2.91853,
        "eps_low": 2.84,
        "eps_high": 3.18,
        "eps_year_ago": 2.84,
        "eps_growth": 0.0277,
        "eps_analysts": 25,
        "revenue_average": 156576228620,
        "revenue_low": 155078500000,
        "revenue_high": 158132000000,
        "revenue_year_ago": 143756000000,
        "revenue_growth": 0.0892,
        "revenue_analysts": 23,
    }
    assert year["eps_growth"] is None


async def test_earnings_reads_zero_analysts_as_no_estimate(ticker, company):
    """Yahoo sends 0 revenue from 0 analysts for VOD.L; that is not a forecast."""
    data = await company.earnings("AAPL")

    year = data["estimates"][1]
    assert year["eps_average"] == 9.43394
    assert {v for k, v in year.items() if k.startswith("revenue_")} == {None}


async def test_earnings_results_keep_only_reported_quarters_newest_first(
    ticker, company
):
    data = await company.earnings("AAPL")

    assert data["results"] == [
        {
            "date": "2026-11-02",
            "eps_estimate": 1.98,
            "eps_reported": 2.1,
            "surprise_percent": 5.8,
        }
    ]


async def test_earnings_for_a_symbol_without_any(ticker, company):
    ticker.calendar = {}
    ticker.earnings_estimate = pd.DataFrame()
    ticker.revenue_estimate = pd.DataFrame()
    ticker.get_earnings_dates = lambda self, limit: None

    assert await company.earnings("SPY") == {}


async def test_news_prefers_the_ticker_feed_and_cleans_text(ticker, search, company):
    ticker.articles = [TICKER_ARTICLE]

    data = await company.news("SPY", 25)

    assert data["source"] == "yahoo_ticker_news"
    article = data["articles"][0]
    assert article["title"] == "Exchange-Traded Funds Edge Higher"
    assert article["source"] == "MT Newswires"
    assert article["published"] == "2026-12-24T13:26:45Z"
    assert article["url"] == "https://finance.yahoo.com/story.html"
    assert len(article["summary"]) <= fetchers_company.SUMMARY_MAX_CHARS
    assert search.queries == []


@pytest.mark.parametrize("feed", [[], RuntimeError("feed is down")])
async def test_news_falls_back_to_search(ticker, search, company, feed):
    """The ticker feed returned nothing for every ticker in October 2026."""
    ticker.articles = feed

    data = await company.news("AAPL", 25)

    assert data["source"] == "yahoo_search"
    assert data["articles"] == [
        {
            "title": "Apple does a thing",
            "source": "Insider Monkey",
            "published": "2026-12-02T04:03:47+00:00",
            "url": "https://finance.yahoo.com/thing.html",
            "summary": None,
        }
    ]


async def test_news_raises_when_the_feed_fails_and_search_is_empty(
    ticker, search, company
):
    ticker.articles = RuntimeError("feed is down")
    search.news = []

    with pytest.raises(RuntimeError, match="feed is down"):
        await company.news("AAPL", 25)


async def test_news_drops_links_that_are_not_web_addresses(ticker, search, company):
    ticker.articles = []
    search.news = [{**SEARCH_ARTICLE, "link": "javascript:alert(1)"}]

    data = await company.news("AAPL", 25)

    assert data["articles"][0]["url"] is None


async def test_statement_rows_line_up_with_periods(ticker, company):
    data = await company.statement("AAPL", "income", "annual")

    _strict_json(data)
    assert data["periods"] == ["2026-09-30", "2025-09-30"]
    assert list(data["line_items"]) == ["Total Revenue", "Net Income", "Diluted EPS"]
    assert data["line_items"]["Total Revenue"] == [478834000000, 416161000000]
    assert data["line_items"]["Diluted EPS"] == [7.46, None]


async def test_statement_for_a_symbol_without_any(ticker, company):
    assert await company.statement("SPY", "cashflow", "quarterly") == {}


async def test_insider_trades_are_plain_rows(ticker, company):
    rows = await company.insider_trades("AAPL")

    _strict_json(rows)
    assert rows == [
        {
            "date": "2026-12-22",
            "insider": "NEWSTEAD JENNIFER",
            "position": "General Counsel",
            "description": "Sale at price 345.04 per share.",
            "shares": 2480,
            "value": 855699,
            "ownership": "direct",
        },
        {
            "date": "2026-12-15",
            "insider": "NEWSTEAD JENNIFER",
            "position": "Officer",
            "description": None,
            "shares": 30104,
            "value": None,
            "ownership": "indirect",
        },
    ]


async def test_filings_link_the_main_document(ticker, company):
    rows = await company.filings("AAPL")

    _strict_json(rows)
    assert rows[0] == {
        "date": "2026-11-03",
        "type": "10-K",
        "title": "Periodic Financial Reports",
        "url": "https://finance.yahoo.com/sec-filing/AAPL/0000320193-26-000026_320193",
        "document_url": "https://cdn.yahoofinance.com/prod/sec-filings/aapl.htm",
    }
    assert rows[1]["document_url"] is None


async def test_ratings_are_plain_data(ticker, company):
    data = await company.ratings("AAPL")

    _strict_json(data)
    assert data["price_targets"]["mean"] == 350.33212
    assert data["recommendations"][1] == {
        "months_ago": 1,
        "strong_buy": 6,
        "buy": 20,
        "hold": 12,
        "sell": 3,
        "strong_sell": 3,
    }


async def test_ratings_without_coverage(ticker, company):
    """A stock no analyst covers still gets its own current price back."""
    ticker.analyst_price_targets = {"current": 3.1}
    ticker.recommendations = pd.DataFrame(
        {
            "period": ["0m"],
            "strongBuy": [0],
            "buy": [0],
            "hold": [0],
            "sell": [0],
            "strongSell": [0],
        }
    )

    assert await company.ratings("HOLO") == {}


# -- the real yfinance code over canned responses ---------------------------


class _Response:
    def __init__(self, status: int, text: str) -> None:
        self.status_code = status
        self.text = text
        self.url = "https://query2.finance.yahoo.com/"

    def json(self):
        return json.loads(self.text)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise HTTPError(f"HTTP Error {self.status_code}: ", 0, self)


@pytest.fixture
def yahoo(monkeypatch):
    """Point yfinance's one request method at `respond(url)`."""
    transport = SimpleNamespace(respond=None, urls=[])

    def make_request(self, url, *args, **kwargs):
        transport.urls.append(url)
        return transport.respond(url)

    monkeypatch.setattr(YfData, "_make_request", make_request)
    YfData.cache_get.cache_clear()
    yield transport
    YfData.cache_get.cache_clear()


_READS = {
    "options": lambda c: c.options("AAPL", None, "2026-12-24"),
    "earnings": lambda c: c.earnings("AAPL"),
    "news": lambda c: c.news("AAPL", 5),
    "statement": lambda c: c.statement("AAPL", "income", "annual"),
    "insider_trades": lambda c: c.insider_trades("AAPL"),
    "filings": lambda c: c.filings("AAPL"),
    "ratings": lambda c: c.ratings("AAPL"),
}


@pytest.mark.parametrize("read", _READS)
async def test_a_server_error_is_raised_not_returned_as_no_data(yahoo, company, read):
    yahoo.respond = lambda url: _Response(500, "<html>oops</html>")

    with pytest.raises((HTTPError, json.JSONDecodeError)):
        await _READS[read](company)


@pytest.mark.parametrize("read", _READS)
async def test_no_data_for_a_symbol_is_empty_not_an_error(yahoo, company, read):
    """What Yahoo sends for a symbol it does not cover."""

    def respond(url):
        if "quoteSummary" in url:
            return _Response(404, '{"quoteSummary": {"result": null}}')
        if "/options/" in url:
            return _Response(200, '{"optionChain": {"result": []}}')
        if "timeseries" in url:
            empty = [{"meta": {"symbol": ["X"], "type": ["annualEBIT"]}}]
            return _Response(200, json.dumps({"timeseries": {"result": empty}}))
        if "calendar/earnings" in url:
            return _Response(200, "<html><p>none</p></html>")
        return _Response(200, "{}")

    yahoo.respond = respond

    assert not await _READS[read](company)


_QUOTE = '{"quoteResponse": {"result": [{"symbol": "AAPL", "currentPrice": 1}]}}'


@pytest.mark.parametrize(
    ("read", "failing"),
    [
        (_READS["options"], "/options/"),
        (_READS["earnings"], "calendar/earnings"),
        (lambda c: c.info("AAPL"), "quoteSummary"),
        # The summary is a 404 here, so only the quote request fails.
        (lambda c: c.info("AAPL"), "v7/finance/quote"),
    ],
    ids=["options", "earnings", "info", "info-quote-only"],
)
async def test_an_error_with_a_readable_body_is_raised(yahoo, company, read, failing):
    """yfinance parses these responses without checking their status, or drops
    the failed half, so an outage would be stored as missing data."""

    def respond(url):
        if failing in url:
            return _Response(503, '{"finance": {"error": "try later"}}')
        if "quoteSummary" in url:
            return _Response(404, '{"quoteSummary": {"result": null}}')
        return _Response(200, _QUOTE)

    yahoo.respond = respond

    with pytest.raises(HTTPError):
        await read(company)


async def test_a_missing_chain_for_a_listed_expiration_is_no_data(yahoo, company):
    """The expiration list loads, and then Yahoo has no chain for the chosen one."""
    listed = {"expirationDates": [1798675200], "options": []}

    def respond(url):
        if "?date=" in url:
            return _Response(404, '{"optionChain": {"result": null}}')
        return _Response(200, json.dumps({"optionChain": {"result": [listed]}}))

    yahoo.respond = respond

    assert await company.options("AAPL", None, "2026-12-24") == {}
    assert any("?date=" in url for url in yahoo.urls)


async def test_info_without_a_quote_still_has_the_company_summary(yahoo, company):
    summary = {"symbol": "AAPL", "assetProfile": {"sector": "Technology"}}

    def respond(url):
        if "v7/finance/quote" in url:
            return _Response(404, '{"quoteResponse": {"result": null}}')
        if "quoteSummary" in url:
            return _Response(200, json.dumps({"quoteSummary": {"result": [summary]}}))
        return _Response(200, "{}")

    yahoo.respond = respond

    assert (await company.info("AAPL"))["sector"] == "Technology"


async def test_info_without_a_company_summary_still_has_the_quote(yahoo, company):
    def respond(url):
        if "quoteSummary" in url:
            return _Response(404, '{"quoteSummary": {"result": null}}')
        return _Response(200, _QUOTE)

    yahoo.respond = respond

    assert (await company.info("AAPL"))["currentPrice"] == 1


async def test_each_read_asks_yahoo_again(yahoo, company):
    """yfinance keeps some responses for the life of the process, which would
    freeze news and statements in a long-running server."""
    yahoo.respond = lambda url: _Response(200, "{}")

    await company.news("AAPL", 5)
    first = len(yahoo.urls)
    await company.news("AAPL", 5)

    assert len(yahoo.urls) == 2 * first


async def test_other_threads_keep_yfinance_default_error_handling(yahoo, monkeypatch):
    """Price history relies on yfinance's default, and runs at the same time."""
    seen: dict[str, bool] = {}

    def look():
        seen["other thread"] = bool(yfinance.config.debug.hide_exceptions)

    with fetchers_company._live_yahoo():
        seen["this thread"] = bool(yfinance.config.debug.hide_exceptions)
        thread = threading.Thread(target=look)
        thread.start()
        thread.join()
    seen["afterwards"] = bool(yfinance.config.debug.hide_exceptions)

    assert seen == {"this thread": False, "other thread": True, "afterwards": True}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (np.int64(5), 5),
        (np.float64(1.5), 1.5),
        (2.0, 2),
        (float("nan"), None),
        (float("inf"), None),
        (np.bool_(True), True),
        (pd.NaT, None),
        (pd.NA, None),
        (None, None),
        (pd.Timestamp("2026-12-24"), "2026-12-24"),
        (date(2026, 12, 24), "2026-12-24"),
        ("  a\n b\u0000 ", "a b"),
        ("", None),
    ],
)
def test_plain(value, expected):
    result = fetchers_company.plain(value)

    assert result == expected
    assert type(result) is type(expected)
