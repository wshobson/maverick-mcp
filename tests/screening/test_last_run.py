"""The newest run of a screen is the latest result, even when nothing qualified.

Each test runs on SQLite, and on a throwaway local PostgreSQL cluster when the
integration tests run.
"""

import uuid
from datetime import date

import pytest
from sqlalchemy import insert, inspect
from sqlalchemy.orm import sessionmaker

from maverick.platform.config import DatabaseSettings
from maverick.platform.db import (
    create_engine_from_settings,
    ensure_schema,
    session_scope,
)
from maverick.screening.data import (
    METADATA,
    SCR_RESULTS,
    read_by_criteria,
    read_last_run,
    read_latest_all,
    read_top,
    replace_screen_snapshot,
)
from maverick.screening.types import LastRun, ScreeningCriteria
from tests.portfolio.conftest import (
    portfolio_postgres_url as screening_postgres_url,  # noqa: F401
)
from tests.screening.test_data import _result

_MONDAY, _TUESDAY, _WEDNESDAY = "2026-12-21", "2026-12-22", "2026-12-23"


@pytest.fixture(
    params=["sqlite", pytest.param("postgresql", marks=pytest.mark.integration)]
)
def engine(tmp_path, request):
    if request.param == "sqlite":
        url = f"sqlite:///{tmp_path}/runs.db"
    else:
        admin_url = request.getfixturevalue("screening_postgres_url")
        admin = create_engine_from_settings(DatabaseSettings(url=admin_url))
        database = "screening_" + uuid.uuid4().hex
        with admin.connect().execution_options(
            isolation_level="AUTOCOMMIT"
        ) as connection:
            connection.exec_driver_sql(f'CREATE DATABASE "{database}"')
        admin.dispose()
        url = admin_url.rsplit("/", 1)[0] + "/" + database
    engine = create_engine_from_settings(DatabaseSettings(url=url))
    yield engine
    engine.dispose()


@pytest.fixture
def factory(engine):
    ensure_schema(engine, METADATA)
    return sessionmaker(bind=engine)


def test_a_run_with_no_match_replaces_an_older_result(factory):
    with session_scope(factory) as session:
        replace_screen_snapshot(session, "bullish", _MONDAY, [_result("OLD")])
        replace_screen_snapshot(
            session, "bearish", _MONDAY, [_result("WEAK", screen="bearish")]
        )
        replace_screen_snapshot(session, "bullish", _TUESDAY, [])

    with session_scope(factory) as session:
        assert read_top(session, "bullish", limit=10) == []
        assert read_by_criteria(session, ScreeningCriteria(), limit=10) == []
        everything = read_latest_all(session)
        assert everything.bullish == []
        # Another screen keeps its own newest run.
        assert [r.symbol for r in everything.bearish] == ["WEAK"]
        assert read_last_run(session, "bullish") == LastRun(
            date_analyzed=_TUESDAY, symbols_qualified=0
        )
        assert read_last_run(session, "bearish") == LastRun(
            date_analyzed=_MONDAY, symbols_qualified=1
        )
        assert read_last_run(session, "supply_demand") is None


def test_the_next_run_with_a_match_is_the_latest_again(factory):
    with session_scope(factory) as session:
        replace_screen_snapshot(session, "bullish", _TUESDAY, [])
        replace_screen_snapshot(session, "bullish", _WEDNESDAY, [_result("NEW")])

    with session_scope(factory) as session:
        [row] = read_top(session, "bullish", limit=10)
    assert (row.symbol, row.date_analyzed) == ("NEW", _WEDNESDAY)


def test_storing_an_older_day_does_not_move_the_last_run_back(factory):
    with session_scope(factory) as session:
        replace_screen_snapshot(session, "bullish", _TUESDAY, [])
        replace_screen_snapshot(session, "bullish", _MONDAY, [_result("OLD")])

    with session_scope(factory) as session:
        assert read_top(session, "bullish", limit=10) == []


def test_a_database_without_a_run_record_uses_its_newest_stored_date(engine):
    """`scr_runs` is newer than `scr_results`, so an upgraded database lacks it."""
    SCR_RESULTS.create(engine)
    factory = sessionmaker(bind=engine)
    with session_scope(factory) as session:
        for day in (_MONDAY, _TUESDAY):
            row = _result(f"S{day[-2:]}").model_dump()
            row["date_analyzed"] = date.fromisoformat(day)
            session.execute(insert(SCR_RESULTS).values(**row))

    ensure_schema(engine, METADATA)

    assert "scr_runs" in inspect(engine).get_table_names()
    with session_scope(factory) as session:
        assert [r.symbol for r in read_top(session, "bullish", limit=10)] == ["S22"]
        assert read_last_run(session, "bullish") == LastRun(
            date_analyzed=_TUESDAY, symbols_qualified=1
        )
        replace_screen_snapshot(session, "bullish", _WEDNESDAY, [])
        assert read_top(session, "bullish", limit=10) == []
