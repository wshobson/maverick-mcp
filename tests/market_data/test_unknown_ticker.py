"""A ticker Yahoo knows nothing about is an error at the tool level only.

The service still returns an empty frame or null figures, which screening,
portfolio and backtesting rely on. NYSE sessions are real; Yahoo is not asked.
"""

from datetime import UTC, date, datetime

import pandas as pd
import pytest

from maverick.market_data import tools
from maverick.market_data.data import list_symbols
from maverick.market_data.fetchers import MoverFetcher, YFinanceFetcher
from maverick.market_data.service import MarketDataService
from maverick.platform.cache import Cache
from maverick.platform.config import CacheSettings, DatabaseSettings
from maverick.platform.db import create_engine_from_settings, session_scope

# Wednesday 2026-12-23, before the New York open. The 25th is a holiday.
_NOW = datetime(2026, 12, 23, 13, tzinfo=UTC)
_KNOWN = "AAPL"


def _history(symbol, start, end, interval="1d") -> pd.DataFrame:
    days = pd.bdate_range(start, end, inclusive="left", name="Date")
    days = days[days < "2026-12-23"]
    if symbol != _KNOWN or days.empty:
        return pd.DataFrame()
    prices = dict.fromkeys(("Open", "High", "Low", "Close"), 100.0)
    return pd.DataFrame({**prices, "Volume": 1000}, index=days)


def _info(symbol) -> dict:
    # What Yahoo sends for a delisted ticker: metadata and no figures.
    return {
        "quoteType": "NONE",
        "symbol": symbol,
        "tradeable": False,
        "financialCurrency": "USD",
        "trailingPegRatio": None,
    }


@pytest.fixture(autouse=True)
def service(tmp_path, monkeypatch) -> MarketDataService:
    service = MarketDataService(
        create_engine_from_settings(
            DatabaseSettings(url=f"sqlite:///{tmp_path}/md.db")
        ),
        Cache(settings=CacheSettings(sqlite_path=str(tmp_path / "cache.db"))),
        YFinanceFetcher(history_fn=_history, info_fn=_info),
        MoverFetcher(),
        clock=lambda: _NOW,
    )
    # Undone after the test, so that no engine outlives it.
    monkeypatch.setattr(tools, "_service", service)
    return service


async def test_history_of_an_unknown_ticker_is_an_error():
    result = await tools.get_price_history("NOPE", "2026-12-01", "2026-12-22")

    assert result == {
        "status": "error",
        "error": (
            "No price history for NOPE between these dates. The ticker may be wrong "
            "or delisted, or it was not listed yet."
        ),
    }


async def test_history_defaults_cover_completed_sessions_too():
    assert (await tools.get_price_history("NOPE"))["status"] == "error"


@pytest.mark.parametrize(
    ("start", "end"),
    [
        pytest.param("2026-12-19", "2026-12-20", id="weekend"),
        pytest.param("2026-11-26", "2026-11-26", id="holiday"),
        pytest.param("2026-12-23", "2026-12-23", id="today-not-finished"),
        pytest.param("2026-12-24", "2026-12-31", id="future"),
        pytest.param("2026-12-22", "2026-12-01", id="reversed"),
    ],
)
async def test_history_without_a_completed_session_is_an_empty_success(start, end):
    for ticker in (_KNOWN, "NOPE"):
        result = await tools.get_price_history(ticker, start, end)

        assert (result["status"], result["record_count"]) == ("success", 0)


async def test_batch_reports_an_unknown_ticker_for_that_ticker_only():
    result = await tools.get_price_history_batch(
        [_KNOWN, "NOPE"], "2026-12-01", "2026-12-22"
    )

    assert result["status"] == "success"
    assert (result["success_count"], result["error_count"]) == (1, 1)
    assert result["results"][_KNOWN]["record_count"] == 16
    assert result["results"]["NOPE"]["status"] == "error"
    assert "No price history for NOPE" in result["results"]["NOPE"]["error"]


async def test_fundamentals_without_any_data_is_an_error():
    assert await tools.get_stock_fundamentals("NOPE") == {
        "status": "error",
        "error": (
            "No fundamentals for NOPE; it may be delisted or not a valid ticker."
        ),
    }


async def test_an_unknown_ticker_does_not_join_the_local_universe(service):
    await tools.get_price_history_batch([_KNOWN, "NOPE"], "2026-12-01", "2026-12-22")

    with session_scope(service._session_factory) as session:
        assert list_symbols(session, include_auto_loaded=False) == [_KNOWN]


async def test_the_service_still_returns_empty_results(service):
    frame = await service.get_price_history(
        "NOPE", date(2026, 12, 1), date(2026, 12, 22)
    )
    fundamentals = await service.get_fundamentals("NOPE")

    assert frame.empty
    assert fundamentals.company.name is None
    assert fundamentals.market_data.current_price is None
