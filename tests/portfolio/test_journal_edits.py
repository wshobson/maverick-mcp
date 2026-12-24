"""Correcting and deleting journal trades, and the statistics they leave.

`strategy_performance` stores a summary per tag, so an edit can leave it wrong.
`_assert_statistics_are_correct` checks it against a journal built from nothing
with only the trades that remain.
"""

import asyncio
import itertools
import random
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal
from typing import Any

import pytest

from maverick.platform.config import DatabaseSettings
from maverick.platform.db import create_engine_from_settings
from maverick.portfolio import journal, service_journal
from maverick.portfolio.service_journal import JournalService
from maverick.portfolio.types import JournalEntryPayload

D = Decimal


@pytest.fixture(
    params=["sqlite", pytest.param("postgresql", marks=pytest.mark.integration)]
)
def services(tmp_path, request):
    """Two services on one database, each with its own connections."""
    url = f"sqlite:///{tmp_path}/journal.db"
    admin = None
    if request.param == "postgresql":
        admin_url = request.getfixturevalue("portfolio_postgres_url")
        admin = create_engine_from_settings(DatabaseSettings(url=admin_url))
        database = "journal_" + uuid.uuid4().hex
        with admin.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.exec_driver_sql(f'CREATE DATABASE "{database}"')
        url = admin_url.rsplit("/", 1)[0] + "/" + database
    engines = [create_engine_from_settings(DatabaseSettings(url=url)) for _ in range(2)]
    yield [JournalService(engine) for engine in engines]
    for engine in engines:
        engine.dispose()
    if admin is not None:
        with admin.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.exec_driver_sql(f'DROP DATABASE "{database}"')
        admin.dispose()


@pytest.fixture
def service(services) -> JournalService:
    return services[0]


async def _open(service: JournalService, **fields: Any) -> JournalEntryPayload:
    trade: dict[str, Any] = {
        "symbol": "AAPL",
        "side": "long",
        "entry_price": D("100"),
        "shares": D("10"),
        "entry_date": "2026-03-02",
    }
    return await service.add_trade(**(trade | fields))


async def _closed(
    service: JournalService, exit_price: str, tags: list[str], **fields: Any
) -> JournalEntryPayload:
    entry = await _open(service, tags=tags, **fields)
    return await service.close_trade(entry.id, D(exit_price), exit_date="2026-03-09")


def _instant(stored: str | None) -> datetime:
    """SQLite drops the time zone, and PostgreSQL returns the session's."""
    assert stored is not None
    return service_journal._resolve_date(stored)


async def _statistics(service: JournalService) -> dict[str, dict[str, Any]]:
    return {
        performance.strategy_tag: performance.model_dump()
        for performance in await service.compare_strategies()
    }


async def _assert_statistics_are_correct(service: JournalService, tmp_path) -> None:
    engine = create_engine_from_settings(
        DatabaseSettings(url=f"sqlite:///{tmp_path}/{uuid.uuid4().hex}.db")
    )
    fresh = JournalService(engine)
    for trade in await service.list_trades(status="closed", limit=1000):
        entry = await fresh.add_trade(
            trade.symbol,
            trade.side,
            D(str(trade.entry_price)),
            D(str(trade.shares)),
            entry_date=trade.entry_date,
            tags=trade.tags,
        )
        closed = await fresh.close_trade(
            entry.id, D(str(trade.exit_price)), exit_date=trade.exit_date
        )
        assert closed.pnl == trade.pnl
    assert await _statistics(service) == await _statistics(fresh)
    engine.dispose()


# -- update: fields -------------------------------------------------------


async def test_update_changes_only_the_fields_given(service):
    before = await _open(service, rationale="gap", tags=["a"], notes="first")

    after = await service.update_trade(before.id, entry_price=D("101.005"))

    assert after == before.model_copy(update={"entry_price": 101.005})
    assert await service.get_trade(before.id) == after


async def test_update_can_change_every_field_of_a_closed_trade(service):
    trade = await _closed(service, "110", ["a"])

    after = await service.update_trade(
        trade.id,
        symbol=" msft ",
        side="SHORT",
        entry_price=D("50"),
        shares=D("4"),
        entry_date="2026-04-01",
        exit_price=D("45.5"),
        exit_date="2026-04-02T10:00:00-04:00",
        rationale="new reason",
        tags=["b"],
        notes="new note",
    )

    assert (after.symbol, after.side) == ("MSFT", "short")
    assert (after.entry_price, after.shares, after.exit_price) == (50, 4, 45.5)
    assert _instant(after.entry_date) == _instant("2026-04-01")
    assert _instant(after.exit_date) == _instant("2026-04-02T14:00:00Z")
    assert (after.rationale, after.tags, after.notes) == (
        "new reason",
        ["b"],
        "new note",
    )
    assert (after.status, after.pnl) == ("closed", 18.0)


async def test_update_clears_a_text_or_the_tags_when_given_an_empty_one(service):
    trade = await _open(service, rationale="gap", tags=["a"], notes="first")

    after = await service.update_trade(trade.id, rationale="", tags=[], notes="")

    assert (after.rationale, after.tags, after.notes) == (None, [], None)


@pytest.mark.parametrize(
    ("changes", "pnl"),
    [
        ({"exit_price": D("90")}, -100.0),
        ({"entry_price": D("104.995")}, 50.05),
        ({"shares": D("0.5")}, 5.0),
        ({"side": "short"}, -100.0),
        ({"side": "short", "exit_price": D("95")}, 50.0),
    ],
)
async def test_update_recalculates_profit_for_a_closed_trade(service, changes, pnl):
    trade = await _closed(service, "110", [])
    assert trade.pnl == 100.0

    assert (await service.update_trade(trade.id, **changes)).pnl == pnl


async def test_update_leaves_an_open_trade_open_and_without_profit(service):
    trade = await _open(service, tags=["a"])

    after = await service.update_trade(trade.id, shares=D("3"), tags=["b"])

    assert (after.status, after.shares, after.pnl) == ("open", 3, None)
    assert await service.compare_strategies() == []


# -- update: refusals -----------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({}, "nothing to change"),
        ({"symbol": "  "}, "symbol must not be blank"),
        ({"side": "buy"}, "side must be long or short"),
        ({"entry_price": D("0")}, "entry_price must be finite and greater than zero"),
        ({"shares": D("-1")}, "shares must be finite and greater than zero"),
        ({"exit_price": D("NaN")}, "exit_price must be finite and greater than zero"),
        ({"entry_date": "soon"}, "Invalid isoformat string"),
        ({"entry_date": "2026-03-10"}, "exit_date must not precede entry_date"),
        ({"exit_date": "2026-03-01"}, "exit_date must not precede entry_date"),
    ],
)
async def test_update_refuses_what_add_and_close_refuse(service, changes, message):
    trade = await _closed(service, "110", ["a"])
    statistics = await _statistics(service)

    with pytest.raises(ValueError, match=message):
        # The valid note must not be saved either.
        await service.update_trade(
            trade.id, **changes, **({"notes": "new"} if changes else {})
        )

    assert await service.get_trade(trade.id) == trade
    assert await _statistics(service) == statistics


async def test_update_can_move_both_dates_of_a_closed_trade_past_the_old_ones(service):
    trade = await _closed(service, "110", [])

    after = await service.update_trade(
        trade.id, entry_date="2026-05-01", exit_date="2026-05-02"
    )

    assert _instant(after.entry_date) == _instant("2026-05-01")
    assert _instant(after.exit_date) == _instant("2026-05-02")


@pytest.mark.parametrize(
    "changes", [{"exit_price": D("110")}, {"exit_date": "2026-03-09"}]
)
async def test_update_sends_an_open_trade_with_an_exit_to_the_close_tool(
    service, changes
):
    trade = await _open(service)

    with pytest.raises(ValueError, match="portfolio_journal_close_trade"):
        await service.update_trade(trade.id, **changes)

    assert await service.get_trade(trade.id) == trade


async def test_update_and_delete_refuse_an_unknown_id(service):
    with pytest.raises(ValueError, match="JournalEntry 7 not found"):
        await service.update_trade(7, notes="x")
    with pytest.raises(ValueError, match="JournalEntry 7 not found"):
        await service.delete_trade(7)


# -- statistics -----------------------------------------------------------


async def test_updating_a_closed_trade_updates_every_one_of_its_tags(service, tmp_path):
    await _closed(service, "110", ["gap", "tech"])  # +100
    trade = await _closed(service, "120", ["gap", "tech", "solo"])  # +200

    await service.update_trade(trade.id, exit_price=D("95"))  # now -50

    statistics = await _statistics(service)
    for tag in ("gap", "tech"):
        assert statistics[tag] == {
            "strategy_tag": tag,
            "period": "all_time",
            "win_count": 1,
            "loss_count": 1,
            "total_pnl": 50.0,
            "avg_win": 100.0,
            "avg_loss": 50.0,
            "expectancy": 25.0,
            "profit_factor": 2.0,
        }
    assert (statistics["solo"]["win_count"], statistics["solo"]["loss_count"]) == (0, 1)
    await _assert_statistics_are_correct(service, tmp_path)


async def test_changing_tags_updates_the_old_and_the_new_ones(service, tmp_path):
    await _closed(service, "110", ["stays", "shared"])
    trade = await _closed(service, "120", ["gone", "shared", "kept"])

    await service.update_trade(trade.id, tags=["kept", "stays", "new"])

    statistics = await _statistics(service)
    assert {tag: s["total_pnl"] for tag, s in statistics.items()} == {
        "stays": 300.0,
        "shared": 100.0,
        "kept": 200.0,
        "new": 200.0,
    }
    assert await service.get_strategy_performance("gone") is None
    await _assert_statistics_are_correct(service, tmp_path)


async def test_deleting_a_closed_trade_updates_every_one_of_its_tags(service, tmp_path):
    await _closed(service, "110", ["shared"])
    trade = await _closed(service, "95", ["shared", "only", "only"])

    assert await service.delete_trade(trade.id) == trade

    assert await service.get_trade(trade.id) is None
    assert await service.get_strategy_performance("only") is None
    shared = await service.get_strategy_performance("shared")
    assert shared is not None
    assert (shared.loss_count, shared.profit_factor) == (0, None)
    await _assert_statistics_are_correct(service, tmp_path)


async def test_deleting_an_open_trade_leaves_the_statistics_alone(service, tmp_path):
    await _closed(service, "110", ["a"])
    trade = await _open(service, tags=["a"])

    await service.delete_trade(trade.id)

    assert [t.status for t in await service.list_trades()] == ["closed"]
    await _assert_statistics_are_correct(service, tmp_path)


async def test_a_break_even_trade_keeps_its_tag_found(service):
    trade = await _closed(service, "110", ["flat"])

    await service.update_trade(trade.id, exit_price=D("100"))

    flat = await service.get_strategy_performance("flat")
    assert flat is not None
    assert (flat.win_count, flat.loss_count, flat.total_pnl) == (0, 0, 0)


@pytest.mark.parametrize("action", ["update", "delete"])
async def test_a_failure_in_the_statistics_undoes_the_whole_change(
    service, monkeypatch, action
):
    await _closed(service, "110", ["a", "b"])
    trade = await _closed(service, "120", ["a", "b"])
    statistics = await _statistics(service)
    save, saved = journal.upsert_strategy_performance, []

    def _fail_on_the_second_tag(*args: Any, **kwargs: Any) -> Any:
        if saved:
            raise RuntimeError("disk full")
        saved.append(save(*args, **kwargs))

    monkeypatch.setattr(journal, "upsert_strategy_performance", _fail_on_the_second_tag)
    with pytest.raises(RuntimeError, match="disk full"):
        if action == "update":
            await service.update_trade(trade.id, exit_price=D("50"))
        else:
            await service.delete_trade(trade.id)

    assert saved
    assert await service.get_trade(trade.id) == trade
    assert await _statistics(service) == statistics


async def test_statistics_stay_correct_through_many_mixed_changes(service, tmp_path):
    rng = random.Random(20261224)
    tags = ["a", "b", "c"]

    def _some_tags() -> list[str]:
        return rng.sample(tags, rng.randint(0, 3))

    def _price() -> Decimal:
        return D(rng.randint(9000, 11000)) / 100

    for _ in range(12):
        await _closed(service, str(_price()), _some_tags())
    for step in range(30):
        trades = await service.list_trades(limit=1000)
        trade = rng.choice(trades)
        action = rng.choice(["price", "tags", "side", "delete", "add"])
        if action == "price":
            await service.update_trade(trade.id, entry_price=_price())
        elif action == "tags":
            await service.update_trade(trade.id, tags=_some_tags())
        elif action == "side":
            await service.update_trade(trade.id, side=rng.choice(["long", "short"]))
        elif action == "delete" and len(trades) > 2:
            await service.delete_trade(trade.id)
        else:
            await _closed(service, str(_price()), _some_tags())
        if step % 5 == 4:
            await _assert_statistics_are_correct(service, tmp_path)


# -- two writers ----------------------------------------------------------


@pytest.mark.parametrize(
    "race",
    ["update", "delete", "close", "update the same trade", "close the same trade"],
)
async def test_two_writers_leave_correct_profit_and_statistics(
    services, monkeypatch, tmp_path, race
):
    """A trade's profit comes from its saved fields, and a tag's statistics from
    every closed trade. Without a lock, a writer that read either one before the
    other committed would save a wrong result."""
    first, second = services
    one = await _closed(first, "110", ["a"])
    two = await _closed(first, "120", ["a"])
    still_open = await _open(first, tags=["a"])
    await second.list_trades()  # create its schema state before the race

    barrier, entries = threading.Barrier(2, timeout=10), itertools.count()
    scope = service_journal.session_scope

    @contextmanager
    def _start_together(*args: Any, **kwargs: Any):
        if next(entries) < 2:  # each writer's first transaction
            barrier.wait()
        with scope(*args, **kwargs) as session:
            yield session

    def _slow(read):
        def _read(*args: Any, **kwargs: Any) -> Any:
            result = read(*args, **kwargs)
            threading.Event().wait(0.1)
            return result

        return _read

    monkeypatch.setattr(service_journal, "session_scope", _start_together)
    monkeypatch.setattr(journal, "read_trade", _slow(journal.read_trade))
    monkeypatch.setattr(
        journal, "read_closed_trades", _slow(journal.read_closed_trades)
    )
    edit = first.update_trade(one.id, exit_price=D("80"))
    match race:
        case "update":
            other = second.update_trade(two.id, exit_price=D("70"))
        case "delete":
            other = second.delete_trade(two.id)
        case "close":
            other = second.close_trade(still_open.id, D("70"))
        case "update the same trade":
            other = second.update_trade(one.id, shares=D("3"))
        case _:
            edit.close()
            edit = first.update_trade(still_open.id, entry_price=D("90"))
            other = second.close_trade(still_open.id, D("70"))
    await asyncio.gather(edit, other)
    monkeypatch.undo()

    await _assert_statistics_are_correct(first, tmp_path)
