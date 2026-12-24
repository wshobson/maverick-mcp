"""Portfolio tools called through an in-memory MCP client, on real services.

`test_tools.py` stubs the services. These tests keep the services and the
database real and replace only the market data, so they also cover what the
client library refuses to send, such as a non-finite number.
"""

from datetime import timedelta
from typing import Any
from unittest.mock import AsyncMock

import pandas as pd
import pytest
from fastmcp import Client, FastMCP
from sqlalchemy import select
from sqlalchemy.orm import Session

from maverick.market_data.calendars import default_calendar, trading_days
from maverick.market_data.data import list_symbols
from maverick.market_data.service import MarketDataService
from maverick.portfolio import tools
from maverick.portfolio.data import PF_PORTFOLIOS
from maverick.portfolio.service import PortfolioService
from maverick.portfolio.service_journal import JournalService
from tests.portfolio.test_service import StubMarketData, _engine, _ohlcv_frame


@pytest.fixture
def market_data() -> StubMarketData:
    return StubMarketData()


@pytest.fixture
def call(tmp_path, market_data):
    engine = _engine(tmp_path)
    tools.configure(
        PortfolioService(engine, market_data),
        JournalService(engine),
    )
    mcp = FastMCP("portfolio")
    tools.register(mcp)

    async def _call(name: str, /, **arguments: Any) -> dict[str, Any]:
        async with Client(mcp) as client:
            return (await client.call_tool(f"portfolio_{name}", arguments)).data

    yield _call
    engine.dispose()


# -- undefined numbers are null -------------------------------------------


async def _closed_trade(call, tag: str, exit_price: float) -> None:
    trade = await call(
        "journal_add_trade",
        symbol="AAPL",
        side="long",
        entry_price=100,
        shares=1,
        tags=[tag],
    )
    closed = await call(
        "journal_close_trade", entry_id=trade["id"], exit_price=exit_price
    )
    assert closed["status"] == "success"


async def test_profit_factor_is_null_without_losing_trades(call):
    await _closed_trade(call, "wins", 110)
    await _closed_trade(call, "flat", 100)
    await _closed_trade(call, "mixed", 104)
    await _closed_trade(call, "mixed", 98)

    single = await call("get_strategy_performance", strategy_tag="wins")
    assert single["status"] == "success"
    assert single["profit_factor"] is None
    assert single["win_count"] == 1

    compared = await call("get_strategy_performance", compare=True)
    assert [
        (s["rank"], s["strategy_tag"], s["profit_factor"])
        for s in compared["strategies"]
    ] == [(1, "wins", None), (2, "mixed", 2.0), (3, "flat", None)]


async def test_comparison_of_a_stock_that_was_priced_at_zero(call, market_data):
    """Yahoo's adjusted prices are stored to 4 places, so a very low one is 0."""
    market_data._frames = {
        "ZERO": _ohlcv_frame([0.0, 1.0, 2.0, 3.0]),
        "DOWN": _ohlcv_frame([10.0, 9.0, 8.0, 7.0]),
        "ONEDAY": _ohlcv_frame([5.0]),
    }

    result = await call("compare_tickers", tickers=["ZERO", "DOWN", "ONEDAY"])

    assert result["status"] == "success"
    performance = {t: c["performance"] for t, c in result["comparison"].items()}
    assert performance["ZERO"]["price_change_pct"] is None
    assert performance["ZERO"]["volatility_annual"] is None
    assert performance["ONEDAY"]["price_change_pct"] is None
    assert performance["ONEDAY"]["volatility_annual"] is None
    assert performance["DOWN"]["price_change_pct"] == -30.0
    assert result["best_performer"] == "DOWN"
    ranks = {
        t: c["rankings"]["performance_rank"] for t, c in result["comparison"].items()
    }
    assert ranks == {"DOWN": 1, "ZERO": 2, "ONEDAY": 3}


async def test_comparison_names_no_best_performer_when_none_is_defined(
    call, market_data
):
    market_data._frames = {
        "A": _ohlcv_frame([5.0]),
        "B": _ohlcv_frame([6.0]),
    }
    result = await call("compare_tickers", tickers=["A", "B"])
    assert result["status"] == "success"
    assert result["best_performer"] is None


@pytest.mark.parametrize(
    "shares,entry_price", [(1e200, 1e200), (1.0, 1e308)], ids=["new", "merged"]
)
async def test_position_risk_too_large_to_compute_is_an_error(
    call, market_data, shares, entry_price
):
    market_data._quotes = {"AAPL": 10.0}
    await call("add_position", ticker="AAPL", shares=100, purchase_price=10)
    result = await call(
        "check_position_risk", ticker="AAPL", shares=shares, entry_price=entry_price
    )
    assert result["status"] == "error"
    assert "too large" in result["error"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"account_size": 1e308, "entry_price": 1e10, "stop_loss": 1e10 - 1},
        {"risk_pct": 1e308, "stop_loss": 100},
        {"account_size": 1e308, "stop_loss": 100 - 1e-9},
    ],
)
async def test_regime_sizing_too_large_to_compute_is_an_error(
    call, market_data, overrides
):
    market_data._frames = {"SPY": _ohlcv_frame([100.0 + i for i in range(61)])}
    arguments = {"account_size": 1e5, "entry_price": 100, "stop_loss": 95, **overrides}
    result = await call("get_regime_adjusted_sizing", **arguments)
    assert result["status"] == "error"
    assert "too large" in result["error"]


# -- the SPY history behind the market regime ----------------------------


async def test_regime_sizing_keeps_spy_out_of_the_users_symbols(tmp_path):
    """Screens run on the symbols the user loaded. SPY joins them only when the
    user asks for SPY."""

    async def history(symbol, start, end, interval="1d"):
        days = trading_days(start, end - timedelta(days=1), default_calendar(symbol))
        frame = _ohlcv_frame([100.0 + i for i in range(len(days))])
        return frame.set_axis(pd.DatetimeIndex(days, name="Date"))

    engine = _engine(tmp_path)
    provider = AsyncMock()
    provider.history.side_effect = history
    service = PortfolioService(
        engine, MarketDataService(engine, AsyncMock(), provider, AsyncMock())
    )

    def user_symbols() -> list[str]:
        with Session(engine) as session:
            return list_symbols(session, include_auto_loaded=False)

    result = await service.get_regime_adjusted_sizing(100000, 100, 95)
    assert result.shares > 0
    assert user_symbols() == []

    await service.compare_tickers("default", "My Portfolio", ["SPY", "AAPL"], 30)
    assert user_symbols() == ["AAPL", "SPY"]
    await service.get_regime_adjusted_sizing(100000, 100, 95)
    assert user_symbols() == ["AAPL", "SPY"]
    engine.dispose()


async def test_regime_sizing_reports_an_unknown_regime(call, market_data):
    market_data._history_errors = {"SPY"}
    result = await call(
        "get_regime_adjusted_sizing", account_size=1e5, entry_price=100, stop_loss=95
    )
    assert result == {
        "status": "error",
        "error": (
            "The market regime could not be determined, so no size was calculated: "
            "SPY prices could not be fetched (history fetch failed for SPY)"
        ),
    }


# -- counts that must be 1 or more ----------------------------------------


@pytest.mark.parametrize("value", [0, -5])
@pytest.mark.parametrize("tool", ["compare_tickers", "correlation_analysis"])
async def test_days_below_one_are_rejected_before_any_price_is_fetched(
    call, market_data, tool, value
):
    market_data._frames = {
        "AAPL": _ohlcv_frame([100.0 + i % 7 for i in range(60)]),
        "MSFT": _ohlcv_frame([100.0 + i % 5 for i in range(60)]),
    }
    result = await call(tool, tickers=["AAPL", "MSFT"], days=value)
    assert result == {
        "status": "error",
        "error": f"days must be 1 or more, got {value}",
    }
    assert market_data.history_calls == []


@pytest.mark.parametrize("value", [0, -1])
async def test_journal_limit_below_one_is_rejected(call, value):
    await _closed_trade(call, "a", 110)
    result = await call("journal_list_trades", limit=value)
    assert result == {
        "status": "error",
        "error": f"limit must be 1 or more, got {value}",
    }
    assert (await call("journal_list_trades", limit=1))["count"] == 1


# -- watchlist and journal symbols, and watchlist names -------------------


async def test_symbols_are_trimmed_and_keep_their_class_share_spelling(call):
    watchlist = (await call("watchlist_create", name="Tech"))["id"]
    for symbol, stored in ((" aapl\n", "AAPL"), ("brk-b ", "BRK-B"), ("bf.b", "BF.B")):
        item = await call("watchlist_add", watchlist_id=watchlist, symbol=symbol)
        trade = await call(
            "journal_add_trade", symbol=symbol, side="long", entry_price=1, shares=1
        )
        assert (item["symbol"], trade["symbol"]) == (stored, stored)
        listed = await call("journal_list_trades", symbol=f" {symbol} ")
        assert [t["id"] for t in listed["trades"]] == [trade["id"]]

    removed = await call("watchlist_remove", watchlist_id=watchlist, symbol="\tAapl ")
    assert (removed["symbol"], removed["removed"]) == ("AAPL", True)
    brief = await call("watchlist_brief", watchlist_id=watchlist)
    assert [item["symbol"] for item in brief["items"]] == ["BRK-B", "BF.B"]


@pytest.mark.parametrize("blank", ["", " \n\t"])
async def test_blank_symbols_and_names_are_rejected_without_writing(call, blank):
    watchlist = (await call("watchlist_create", name="Tech"))["id"]
    trade = {"side": "long", "entry_price": 1, "shares": 1}
    for tool, arguments in (
        ("watchlist_add", {"watchlist_id": watchlist, "symbol": blank}),
        ("watchlist_remove", {"watchlist_id": watchlist, "symbol": blank}),
        ("journal_add_trade", {"symbol": blank, **trade}),
        ("journal_list_trades", {"symbol": blank}),
    ):
        result = await call(tool, **arguments)
        assert result == {"status": "error", "error": "symbol must not be blank"}
    assert await call("watchlist_create", name=blank) == {
        "status": "error",
        "error": "name must not be blank",
    }

    assert (await call("watchlist_list"))["count"] == 1
    assert (await call("watchlist_brief", watchlist_id=watchlist))["count"] == 0
    assert (await call("journal_list_trades"))["count"] == 0


# -- clearing a portfolio that does not exist -----------------------------


async def test_clearing_an_unknown_portfolio_creates_nothing(call, tmp_path):
    result = await call("clear_portfolio", confirm=True, portfolio_name="Typo")
    assert result == {"status": "success", "positions_cleared": 0}
    removed = await call("remove_position", ticker="AAPL", portfolio_name="Typo")
    assert removed["status"] == "error"
    with _engine(tmp_path).connect() as connection:
        assert connection.execute(select(PF_PORTFOLIOS)).all() == []

    await call("add_position", ticker="AAPL", shares=1, purchase_price=10)
    result = await call("clear_portfolio", confirm=True)
    assert result == {"status": "success", "positions_cleared": 1}
    result = await call("clear_portfolio", confirm=True)
    assert result == {"status": "success", "positions_cleared": 0}


# -- holdings valued at cost because their price could not be fetched -----


async def test_risk_tools_list_the_holdings_they_value_at_cost(call, market_data):
    market_data._quotes = {"AAPL": 50.0, "MSFT": 100.0, "KO": 100.0}
    for ticker in ("AAPL", "MSFT", "KO"):
        await call("add_position", ticker=ticker, shares=10, purchase_price=100)

    async def results() -> list[dict[str, Any]]:
        return [
            await call("get_risk_dashboard"),
            await call("get_risk_alerts"),
            await call("check_position_risk", ticker="KO", shares=10, entry_price=100),
        ]

    priced = await results()
    assert [result["valued_at_cost"] for result in priced] == [[], [], []]
    assert "drawdown" in [alert["alert_type"] for alert in priced[1]["alerts"]]

    # AAPL's loss is hidden, and the result says why.
    market_data._quote_errors = {"AAPL", "KO"}
    unpriced = await results()
    assert [result["status"] for result in unpriced] == ["success"] * 3
    assert [result["valued_at_cost"] for result in unpriced] == [["AAPL", "KO"]] * 3
    assert unpriced[0]["total_value"] == 3000.0
    assert "drawdown" not in [alert["alert_type"] for alert in unpriced[1]["alerts"]]
    assert "valued_at_cost" not in unpriced[2]["current"]


# -- allowed values in the input schema -----------------------------------


async def test_journal_side_and_status_list_their_allowed_values(call):
    mcp = FastMCP("portfolio")
    tools.register(mcp)
    async with Client(mcp) as client:
        schemas = {
            tool.name: tool.input_schema["properties"]
            for tool in await client.list_tools()
        }
    side = schemas["portfolio_journal_add_trade"]["side"]
    assert side["type"] == "string"
    assert side["enum"] == ["long", "short"]
    assert side["description"]
    status = schemas["portfolio_journal_list_trades"]["status"]
    assert status["anyOf"] == [
        {"type": "string", "enum": ["open", "closed"]},
        {"type": "null"},
    ]
    assert status["default"] is None
    assert status["description"]


async def test_journal_side_still_accepts_any_letter_case(call):
    """The enum guides the client. The server decides, as it did before."""
    trade = {"symbol": "AAPL", "entry_price": 1, "shares": 1}
    for side in ("LONG", "Short", "long"):
        added = await call("journal_add_trade", side=side, **trade)
        assert (added["status"], added["side"]) == ("success", side.lower())
    assert await call("journal_add_trade", side="buy", **trade) == {
        "status": "error",
        "error": "side must be long or short",
    }
    assert (await call("journal_list_trades", status="open"))["count"] == 3
    assert (await call("journal_list_trades", status="closed"))["count"] == 0


# -- deleting a watchlist, correcting and deleting a trade ----------------


async def test_watchlist_delete_removes_the_list_and_its_entries(call):
    tech = await call("watchlist_create", name="Tech")
    other = await call("watchlist_create", name="Other")
    for watchlist, symbol in ((tech, "AAPL"), (tech, "MSFT"), (tech, "AAPL")):
        await call("watchlist_add", watchlist_id=watchlist["id"], symbol=symbol)
    await call("watchlist_add", watchlist_id=other["id"], symbol="XOM")

    assert await call("watchlist_delete", watchlist_id=tech["id"]) == {
        "status": "success",
        "watchlist_id": tech["id"],
        "name": "Tech",
        "symbols_removed": 3,
    }

    listed = await call("watchlist_list")
    assert [item["name"] for item in listed["watchlists"]] == ["Other"]
    assert (await call("watchlist_brief", watchlist_id=other["id"]))["count"] == 1
    not_found = {"status": "error", "error": f"Watchlist {tech['id']} not found"}
    assert await call("watchlist_delete", watchlist_id=tech["id"]) == not_found
    assert await call("watchlist_brief", watchlist_id=tech["id"]) == not_found


async def test_a_new_watchlist_does_not_inherit_a_deleted_one(call):
    """SQLite gives the ID of a deleted last row to the next one."""
    old = await call("watchlist_create", name="Tech")
    await call("watchlist_add", watchlist_id=old["id"], symbol="AAPL")
    await call("watchlist_delete", watchlist_id=old["id"])

    new = await call("watchlist_create", name="Tech")

    assert new["id"] == old["id"]
    assert (await call("watchlist_brief", watchlist_id=new["id"]))["count"] == 0


async def test_journal_update_corrects_a_closed_trade_and_its_statistics(call):
    await _closed_trade(call, "gap", 110)
    trade_id = (await call("journal_list_trades"))["trades"][0]["id"]

    updated = await call(
        "journal_update_trade",
        entry_id=trade_id,
        side="SHORT",
        exit_price=104,
        tags=["fade"],
    )

    assert (updated["status"], updated["trade_status"]) == ("success", "closed")
    assert (updated["side"], updated["pnl"], updated["tags"]) == (
        "short",
        -4,
        ["fade"],
    )
    assert not (await call("get_strategy_performance", strategy_tag="gap"))["found"]
    fade = await call("get_strategy_performance", strategy_tag="fade")
    assert (fade["loss_count"], fade["total_pnl"]) == (1, -4)


async def test_journal_update_errors_change_nothing(call):
    trade = await call(
        "journal_add_trade", symbol="AAPL", side="long", entry_price=100, shares=1
    )
    before = await call("journal_review", entry_id=trade["id"])
    for arguments, message in (
        ({}, "nothing to change"),
        ({"exit_price": 110}, "portfolio_journal_close_trade"),
        ({"side": "buy"}, "side must be long or short"),
        ({"entry_date": "soon"}, "entry_date must be an ISO 8601 date"),
        ({"exit_date": "soon"}, "exit_date must be an ISO 8601 date"),
        ({"shares": 0}, "shares must be finite and greater than zero"),
    ):
        result = await call("journal_update_trade", entry_id=trade["id"], **arguments)
        assert result["status"] == "error"
        assert message in result["error"]
    assert await call("journal_review", entry_id=trade["id"]) == before


async def test_journal_delete_returns_the_trade_it_deleted(call):
    await _closed_trade(call, "gap", 110)
    [listed] = (await call("journal_list_trades"))["trades"]

    deleted = await call("journal_delete_trade", entry_id=listed["id"])

    assert deleted == {**listed, "status": "success", "trade_status": "closed"}
    assert not (await call("journal_review", entry_id=listed["id"]))["found"]
    assert not (await call("get_strategy_performance", strategy_tag="gap"))["found"]
    assert (await call("get_strategy_performance", compare=True))["count"] == 0
    assert await call("journal_delete_trade", entry_id=listed["id"]) == {
        "status": "error",
        "error": f"JournalEntry {listed['id']} not found",
    }


# -- a wrong portfolio name is easy to spot -------------------------------


async def test_an_empty_portfolio_lists_the_names_that_have_positions(call):
    for name, user in (("Roth IRA", "default"), ("Main", "default"), ("X", "sam")):
        await call(
            "add_position",
            ticker="AAPL",
            shares=1,
            purchase_price=100,
            portfolio_name=name,
            user_id=user,
        )
    await call(
        "add_position",
        ticker="AAPL",
        shares=1,
        purchase_price=100,
        portfolio_name="Sold",
    )
    await call("clear_portfolio", confirm=True, portfolio_name="Sold")

    empty = await call("get_my_portfolio", portfolio_name="roth ira")
    assert (empty["status"], empty["positions"]) == ("success", [])
    assert empty["saved_portfolios"] == ["Main", "Roth IRA"]
    unknown_user = await call("get_my_portfolio", user_id="nobody")
    assert unknown_user["saved_portfolios"] == []
    held = await call("get_my_portfolio", portfolio_name="Main")
    assert "saved_portfolios" not in held
