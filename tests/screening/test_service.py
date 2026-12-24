"""Tests for maverick.screening.service.

Fixtures are shared with `test_screens.py`'s hand-verified frames (bullish
120, bearish 100, supply_demand 100/momentum 100.0 -- all reconfirmed against
the real rubric functions while designing this fixture set) so the exact
qualifying counts below are known ground truth, not guesses.
"""

import threading
from datetime import date, timedelta
from typing import get_args

import numpy as np
import pandas as pd
import pytest
from sqlalchemy.orm import sessionmaker

import maverick.market_data.data as md_data
import maverick.screening.service as screening_service
from maverick.market_data.fetchers import MoverFetcher, YFinanceFetcher
from maverick.market_data.service import MarketDataService
from maverick.platform.cache import Cache
from maverick.platform.config import CacheSettings, DatabaseSettings
from maverick.platform.db import (
    create_engine_from_settings,
    ensure_schema,
    session_scope,
)
from maverick.screening.config import ScreeningSettings
from maverick.screening.data import METADATA, replace_screen_snapshot
from maverick.screening.service import ScreeningService
from maverick.screening.types import (
    LastRun,
    ScreeningCriteria,
    ScreeningResult,
    ScreenName,
    ScreenUniverse,
)


def _engine(tmp_path):
    settings = DatabaseSettings(
        url=f"sqlite:///{tmp_path}/screening.db", use_pooling=True
    )
    return create_engine_from_settings(settings)


def _sawtooth_uptrend(n: int, start: float, up_step: float, down_step: float):
    closes = [start]
    for i in range(1, n):
        cycle = i % 4
        step = -down_step if cycle == 3 else up_step
        closes.append(closes[-1] + step)
    return closes


def _bullish_frame() -> pd.DataFrame:
    """260-row sawtooth uptrend: qualifies bullish (score 120) and
    supply_demand (score 100, momentum_score 100.0); never bearish."""
    n = 260
    closes = _sawtooth_uptrend(n, start=100.0, up_step=1.0, down_step=1.2)
    volumes = [1_000_000.0] * n
    volumes[-1] = 2_500_000.0
    close_arr = np.array(closes, dtype=float)
    index = pd.date_range("2020-01-01", periods=n, freq="B", name="Date")
    return pd.DataFrame(
        {
            "Open": close_arr - 0.1,
            "High": close_arr + 0.5,
            "Low": close_arr - 0.5,
            "Close": close_arr,
            "Volume": np.array(volumes, dtype=float),
        },
        index=index,
    )


def _bearish_frame() -> pd.DataFrame:
    """260-row contracting sell-off: qualifies bearish (score 100); never
    bullish or supply_demand."""
    n = 260
    closes: list[float] = []
    ranges: list[float] = []
    price = 300.0
    for i in range(220):
        cycle = i % 4
        step = 1.0 if cycle == 3 else -1.4
        price += step
        closes.append(price)
        ranges.append(4.0)
    for _i in range(220, 240):
        price += -1.6
        closes.append(price)
        ranges.append(4.0)
    for _i in range(240, n):
        price += -1.6
        closes.append(price)
        ranges.append(0.4)
    close_arr = np.array(closes, dtype=float)
    range_arr = np.array(ranges, dtype=float)
    index = pd.date_range("2020-01-01", periods=n, freq="B", name="Date")
    volumes = [1_000_000.0] * n
    volumes[-1] = 1_500_000.0
    return pd.DataFrame(
        {
            "Open": close_arr + range_arr / 2,
            "High": close_arr + range_arr,
            "Low": close_arr - range_arr,
            "Close": close_arr,
            "Volume": np.array(volumes, dtype=float),
        },
        index=index,
    )


def _short_frame() -> pd.DataFrame:
    """100-row frame: shorter than min_history_days (200), so every rubric
    returns None regardless of shape."""
    n = 100
    index = pd.date_range("2020-01-01", periods=n, freq="B", name="Date")
    closes = np.linspace(100.0, 110.0, n)
    return pd.DataFrame(
        {
            "Open": closes - 0.1,
            "High": closes + 0.5,
            "Low": closes - 0.5,
            "Close": closes,
            "Volume": np.full(n, 1_000_000.0),
        },
        index=index,
    )


class StubMarketData:
    """Async fake matching `MarketDataService.get_price_history`'s surface."""

    def __init__(
        self,
        frames: dict[str, pd.DataFrame],
        errors: set[str] | None = None,
        large_caps: list[str] | None = None,
        large_caps_error: Exception | None = None,
    ):
        self._frames = frames
        self._errors = errors or set()
        self._large_caps = large_caps or []
        self._large_caps_error = large_caps_error
        self.calls: list[tuple[str, date | None, date | None]] = []
        self.auto_loaded: set[str] = set()
        self.large_cap_limits: list[int] = []

    async def get_price_history(
        self,
        symbol: str,
        start: date | None,
        end: date | None,
        *,
        auto_loaded: bool = False,
    ) -> pd.DataFrame:
        self.calls.append((symbol, start, end))
        if auto_loaded:
            self.auto_loaded.add(symbol)
        if symbol in self._errors:
            raise RuntimeError(f"fetch failed for {symbol}")
        return self._frames[symbol]

    async def get_large_cap_symbols(self, limit: int) -> list[str]:
        self.large_cap_limits.append(limit)
        if self._large_caps_error is not None:
            raise self._large_caps_error
        return list(self._large_caps)


_UNIVERSE = ["BULL", "BEAR", "SHORT", "ERR"]


def _market_data() -> StubMarketData:
    return StubMarketData(
        frames={
            "BULL": _bullish_frame(),
            "BEAR": _bearish_frame(),
            "SHORT": _short_frame(),
        },
        errors={"ERR"},
    )


def _service(
    tmp_path, market_data=None, universe=None, settings=None
) -> ScreeningService:
    engine = _engine(tmp_path)
    return ScreeningService(
        engine,
        market_data if market_data is not None else _market_data(),  # ty: ignore[invalid-argument-type]  # duck-typed stub
        settings=settings,
        universe_fn=lambda: universe if universe is not None else list(_UNIVERSE),
    )


def _bullish_rows(n: int) -> list[ScreeningResult]:
    return [
        ScreeningResult(
            symbol=f"SYM{i}",
            screen="bullish",
            date_analyzed=date.today().isoformat(),
            close=100.0 + i,
            combined_score=100 - i,
            momentum_score=None,
            indicators={"close": 100.0 + i},
            flags={"close_above_sma50": True},
            reason="seeded",
        )
        for i in range(n)
    ]


def _seeded_service(tmp_path, n_bullish_rows: int, settings=None) -> ScreeningService:
    """A service backed by `n_bullish_rows` directly-persisted bullish rows
    (bypassing compute entirely), for testing query-side limit/clamp
    behavior in isolation from the rubric pipeline."""
    engine = _engine(tmp_path)
    ensure_schema(engine, METADATA)
    if n_bullish_rows:
        with session_scope(sessionmaker(bind=engine)) as session:
            replace_screen_snapshot(
                session,
                "bullish",
                date.today().isoformat(),
                _bullish_rows(n_bullish_rows),
            )
    return ScreeningService(
        engine,
        StubMarketData(frames={}),  # ty: ignore[invalid-argument-type]  # duck-typed stub
        settings=settings,
        universe_fn=lambda: [],
    )


# ---------------------------------------------------------------------------
# run_all_screens: compute + persist
# ---------------------------------------------------------------------------


async def test_run_all_screens_persists_exact_rows_and_counts(tmp_path):
    market_data = _market_data()
    service = _service(tmp_path, market_data=market_data)

    runs = await service.run_all_screens()

    assert set(runs) == {"bullish", "bearish", "supply_demand"}
    for screen, run in runs.items():
        assert run.screen == screen
        # All 4 universe symbols are attempted per screen, including "ERR"
        # (its failed fetch is counted here, not silently dropped).
        assert run.symbols_screened == 4
        assert run.symbols_failed == 1
        assert run.date_analyzed == date.today().isoformat()
        assert run.duration_seconds >= 0.0

    assert runs["bullish"].symbols_qualified == 1
    assert runs["bearish"].symbols_qualified == 1
    assert runs["supply_demand"].symbols_qualified == 1

    # Fetch-once/score-thrice: each universe symbol's history is fetched
    # exactly once for the whole sweep, not once per screen (3x).
    assert len(market_data.calls) == len(_UNIVERSE)
    assert {call[0] for call in market_data.calls} == set(_UNIVERSE)

    bullish_rows = await service.get_bullish()
    assert [r.symbol for r in bullish_rows] == ["BULL"]
    assert bullish_rows[0].combined_score == 120

    bearish_rows = await service.get_bearish()
    assert [r.symbol for r in bearish_rows] == ["BEAR"]
    assert bearish_rows[0].combined_score == 100

    supply_demand_rows = await service.get_supply_demand()
    assert [r.symbol for r in supply_demand_rows] == ["BULL"]
    assert supply_demand_rows[0].combined_score == 100
    assert supply_demand_rows[0].momentum_score == 100.0


async def test_run_screen_single_screen_only_touches_that_screen(tmp_path):
    service = _service(tmp_path)

    run = await service.run_screen("bullish")

    assert run.screen == "bullish"
    assert run.symbols_screened == 4
    assert run.symbols_qualified == 1
    assert run.symbols_failed == 1

    # bearish and supply_demand were never run: their tables stay empty.
    assert await service.get_bearish() == []
    assert await service.get_supply_demand() == []


async def test_run_screen_scores_rubrics_off_the_event_loop_thread(
    tmp_path, monkeypatch
):
    """Rubric scoring is CPU-bound pandas work; it runs in a worker thread
    so a large universe does not block the event loop."""
    scoring_threads: list[int] = []
    real_score_bullish = screening_service._SCREEN_FUNCS["bullish"]

    def _recording_score_bullish(symbol, frame, settings):
        scoring_threads.append(threading.get_ident())
        return real_score_bullish(symbol, frame, settings)

    monkeypatch.setitem(
        screening_service._SCREEN_FUNCS, "bullish", _recording_score_bullish
    )
    service = _service(tmp_path)

    run = await service.run_screen("bullish")

    assert run.symbols_qualified == 1
    # One call per successfully fetched frame (BULL, BEAR, SHORT).
    assert len(scoring_threads) == 3
    assert threading.get_ident() not in scoring_threads


async def test_run_screen_unknown_screen_raises_value_error(tmp_path):
    service = _service(tmp_path)

    with pytest.raises(ValueError, match="bogus"):
        await service.run_screen("bogus")  # ty: ignore[invalid-argument-type]  # bad input on purpose


async def test_rerun_same_day_replaces_not_duplicates(tmp_path):
    service = _service(tmp_path)

    first = await service.run_screen("bullish")
    second = await service.run_screen("bullish")

    assert first.symbols_qualified == second.symbols_qualified == 1
    rows = await service.get_bullish()
    assert len(rows) == 1


async def test_universe_is_capped_at_settings_universe_max(tmp_path):
    market_data = _market_data()
    service = _service(
        tmp_path,
        market_data=market_data,
        settings=ScreeningSettings(universe_max=2),
    )

    run = await service.run_screen("bullish")

    assert run.symbols_screened == 2
    assert run.symbols_failed == 0
    # Only the first two universe entries ("BULL", "BEAR") were fetched.
    assert {call[0] for call in market_data.calls} == {"BULL", "BEAR"}


async def test_fetch_failure_is_skipped_and_logged_not_fatal(tmp_path, caplog):
    service = _service(tmp_path)

    with caplog.at_level("WARNING"):
        run = await service.run_screen("bullish")

    assert run.symbols_screened == 4
    assert run.symbols_qualified == 1
    assert run.symbols_failed == 1
    assert any("ERR" in record.message for record in caplog.records)


@pytest.mark.parametrize(
    "market_data",
    [
        StubMarketData(frames={}, errors=set(_UNIVERSE)),
        StubMarketData(frames={symbol: pd.DataFrame() for symbol in _UNIVERSE}),
    ],
    ids=["every fetch raises", "every frame is empty"],
)
async def test_zero_successful_fetches_preserves_prior_snapshot(
    tmp_path, caplog, market_data
):
    """When every fetch in a sweep fails or returns no bars,
    `replace_screen_snapshot` must be skipped entirely, not called with an
    empty row list.

    Skipping matters specifically when a good snapshot is already persisted
    for *today's* date: `replace_screen_snapshot` deletes-then-inserts by
    exact `screen`/`date_analyzed` match, so calling it unconditionally with
    zero qualifying rows would delete today's good rows and insert nothing,
    wiping the snapshot. Seeding a good snapshot for today and then running
    a fully-failing compute reproduces that wipe unless the gate holds.
    """
    engine = _engine(tmp_path)
    ensure_schema(engine, METADATA)
    good_rows = [
        ScreeningResult(
            symbol="BULL",
            screen="bullish",
            date_analyzed=date.today().isoformat(),
            close=150.0,
            combined_score=120,
            momentum_score=None,
            indicators={"close": 150.0},
            flags={"close_above_sma50": True},
            reason="seeded good snapshot",
        )
    ]
    with session_scope(sessionmaker(bind=engine)) as session:
        replace_screen_snapshot(session, "bullish", date.today().isoformat(), good_rows)

    service = ScreeningService(
        engine,
        market_data,
        universe_fn=lambda: list(_UNIVERSE),
    )

    with caplog.at_level("WARNING"):
        run = await service.run_screen("bullish")

    assert run.symbols_screened == len(_UNIVERSE)
    assert run.symbols_failed == len(_UNIVERSE)
    assert run.symbols_qualified == 0
    assert any(
        "bullish" in record.message and "skipping" in record.message
        for record in caplog.records
    )

    rows = await service.get_bullish()
    assert [r.symbol for r in rows] == ["BULL"]
    assert rows[0].combined_score == 120


# ---------------------------------------------------------------------------
# query methods: typed results, defaults, and clamping
# ---------------------------------------------------------------------------


async def test_get_bullish_min_score_filters(tmp_path):
    service = _service(tmp_path)
    await service.run_screen("bullish")

    assert len(await service.get_bullish(min_score=200)) == 0
    assert len(await service.get_bullish(min_score=100)) == 1


async def test_get_bullish_limit_defaults_to_settings_default_limit(tmp_path):
    service = _seeded_service(
        tmp_path, n_bullish_rows=5, settings=ScreeningSettings(default_limit=3)
    )

    rows = await service.get_bullish()

    assert [r.symbol for r in rows] == ["SYM0", "SYM1", "SYM2"]


async def test_get_bullish_limit_is_clamped_to_settings_max_limit(tmp_path):
    service = _seeded_service(
        tmp_path, n_bullish_rows=5, settings=ScreeningSettings(max_limit=2)
    )

    rows = await service.get_bullish(limit=100)

    assert len(rows) == 2


@pytest.mark.parametrize("limit", [0, -1])
async def test_a_limit_below_one_is_rejected_by_every_getter(tmp_path, limit):
    """A negative LIMIT means "every row" to SQLite and is an error in PostgreSQL."""
    service = _seeded_service(tmp_path, n_bullish_rows=2)

    for read in (
        service.get_bullish(limit=limit),
        service.get_bearish(limit=limit),
        service.get_supply_demand(limit=limit),
        service.get_by_criteria(ScreeningCriteria(), limit=limit),
    ):
        with pytest.raises(ValueError, match=f"limit must be at least 1, not {limit}"):
            await read

    assert len(await service.get_bullish(limit=1)) == 1


async def test_get_supply_demand_min_momentum_score_filters(tmp_path):
    service = _service(tmp_path)
    await service.run_screen("supply_demand")

    assert len(await service.get_supply_demand(min_momentum_score=101.0)) == 0
    assert len(await service.get_supply_demand(min_momentum_score=99.0)) == 1


async def test_get_all_returns_latest_snapshot_per_screen(tmp_path):
    service = _service(tmp_path)
    await service.run_all_screens()

    all_results = await service.get_all()

    assert [r.symbol for r in all_results.bullish] == ["BULL"]
    assert [r.symbol for r in all_results.bearish] == ["BEAR"]
    assert [r.symbol for r in all_results.supply_demand] == ["BULL"]


async def test_get_by_criteria_filters_bullish_snapshot(tmp_path):
    service = _service(tmp_path)
    await service.run_screen("bullish")

    matching = await service.get_by_criteria(ScreeningCriteria(min_combined_score=100))
    assert [r.symbol for r in matching] == ["BULL"]

    empty = await service.get_by_criteria(ScreeningCriteria(min_combined_score=200))
    assert empty == []


async def test_get_by_criteria_filters_by_the_momentum_a_run_stored(tmp_path):
    service = _service(tmp_path)
    await service.run_screen("bullish")

    matching = await service.get_by_criteria(ScreeningCriteria(min_momentum_score=100))
    assert [(r.symbol, r.momentum_score) for r in matching] == [("BULL", 100.0)]

    assert (
        await service.get_by_criteria(ScreeningCriteria(min_momentum_score=101)) == []
    )


@pytest.mark.parametrize("screen", get_args(ScreenName))
async def test_get_by_criteria_filters_the_chosen_screen(tmp_path, screen):
    """Every screen stores the price, volume and score that the filters read."""
    service = _service(tmp_path)
    await service.run_all_screens("local")
    everything = await service.get_by_criteria(ScreeningCriteria(), screen=screen)
    assert everything
    assert {row.screen for row in everything} == {screen}

    best = everything[0]
    volume = best.indicators["volume"]
    assert volume is not None
    met = {
        "max_price": best.close,
        "min_volume": int(volume),
        "min_combined_score": best.combined_score,
    }
    matching = await service.get_by_criteria(ScreeningCriteria(**met), screen=screen)
    assert best in matching

    for missed in (
        {"max_price": min(row.close for row in everything) - 0.01},
        {"min_volume": 10**12},
        {"min_combined_score": best.combined_score + 1},
    ):
        criteria = ScreeningCriteria(**{**met, **missed})
        assert await service.get_by_criteria(criteria, screen=screen) == [], missed


async def test_get_by_criteria_filters_supply_demand_by_momentum(tmp_path):
    service = _service(tmp_path)
    await service.run_screen("supply_demand")
    [row] = await service.get_supply_demand()
    assert row.momentum_score is not None

    for minimum, expected in (
        (row.momentum_score, [row]),
        (row.momentum_score + 1, []),
    ):
        criteria = ScreeningCriteria(min_momentum_score=minimum)
        found = await service.get_by_criteria(criteria, screen="supply_demand")
        assert found == expected


async def test_get_by_criteria_rejects_a_momentum_filter_for_bearish(tmp_path):
    """Bearish rows have no momentum score, so the filter could never match."""
    service = _service(tmp_path)
    await service.run_screen("bearish")

    with pytest.raises(ValueError, match="min_momentum_score does not work with"):
        await service.get_by_criteria(
            ScreeningCriteria(min_momentum_score=0), screen="bearish"
        )


async def test_get_by_criteria_rejects_an_unknown_screen(tmp_path):
    with pytest.raises(ValueError, match="Unknown screen: 'bogus'"):
        await _service(tmp_path).get_by_criteria(
            ScreeningCriteria(),
            screen="bogus",  # ty: ignore[invalid-argument-type]
        )


async def test_get_by_criteria_limit_is_clamped_to_settings_max_limit(tmp_path):
    service = _seeded_service(
        tmp_path, n_bullish_rows=5, settings=ScreeningSettings(max_limit=2)
    )

    rows = await service.get_by_criteria(ScreeningCriteria(), limit=100)

    assert len(rows) == 2


async def test_queries_before_any_run_return_empty(tmp_path):
    service = _service(tmp_path)

    assert await service.get_bullish() == []
    assert await service.get_bearish() == []
    assert await service.get_supply_demand() == []
    all_results = await service.get_all()
    assert all_results.bullish == []
    assert all_results.bearish == []
    assert all_results.supply_demand == []


# ---------------------------------------------------------------------------
# universe_fn: default reads maverick.market_data.data.list_symbols
# ---------------------------------------------------------------------------


async def test_default_universe_fn_reads_market_data_symbols(tmp_path):
    engine = _engine(tmp_path)
    ensure_schema(engine, md_data.METADATA)
    ensure_schema(engine, METADATA)
    dates = pd.date_range("2020-01-01", periods=2, freq="B")
    bars = pd.DataFrame(
        {
            "Open": [1.0, 1.0],
            "High": [1.0, 1.0],
            "Low": [1.0, 1.0],
            "Close": [1.0, 1.0],
            "Volume": [100, 100],
        },
        index=pd.DatetimeIndex(dates, name="Date"),
    )
    with session_scope(sessionmaker(bind=engine)) as session:
        md_data.write_price_bars(session, "ZZZZ", bars)

    market_data = StubMarketData(frames={"ZZZZ": _short_frame()})
    service = ScreeningService(engine, market_data)  # ty: ignore[invalid-argument-type]  # duck-typed stub

    run = await service.run_screen("bullish")

    assert run.symbols_screened == 1
    assert market_data.calls[0][0] == "ZZZZ"


# ---------------------------------------------------------------------------
# universe: the user's own symbols first, then the largest US stocks
# ---------------------------------------------------------------------------


def _short_frames(*symbols: str) -> dict[str, pd.DataFrame]:
    return {symbol: _short_frame() for symbol in symbols}


async def test_combined_universe_screens_large_caps_on_an_empty_database(tmp_path):
    market_data = StubMarketData(
        frames={
            "AAPL": _bullish_frame(),
            "MSFT": _bearish_frame(),
            "NVDA": _short_frame(),
        },
        large_caps=["AAPL", "MSFT", "NVDA"],
    )
    service = _service(tmp_path, market_data=market_data, universe=[])

    runs = await service.run_all_screens()

    for run in runs.values():
        assert run.symbols_screened == 3
        assert run.universe == ScreenUniverse(
            requested="combined",
            used="combined",
            symbols_local=0,
            symbols_large_cap=3,
        )
    assert market_data.auto_loaded == {"AAPL", "MSFT", "NVDA"}
    assert [r.symbol for r in await service.get_bullish()] == ["AAPL"]
    assert [r.symbol for r in await service.get_bearish()] == ["MSFT"]


async def test_combined_universe_puts_own_symbols_first_and_caps_the_total(tmp_path):
    large_caps = ["AAPL", "MSFT", "NVDA", "AMZN"]
    market_data = StubMarketData(
        frames=_short_frames("ZETA", "YARN", *large_caps), large_caps=large_caps
    )
    service = _service(
        tmp_path,
        market_data=market_data,
        universe=["YARN", "ZETA"],
        settings=ScreeningSettings(universe_max=4),
    )

    run = await service.run_screen("bullish")

    assert sorted(call[0] for call in market_data.calls) == [
        "AAPL",
        "MSFT",
        "YARN",
        "ZETA",
    ]
    assert run.symbols_screened == 4
    assert run.universe.symbols_local == 2
    assert run.universe.symbols_large_cap == 2
    assert run.universe.note is None
    # Only the symbols the screen added itself are loaded as automatic.
    assert market_data.auto_loaded == {"AAPL", "MSFT"}
    assert market_data.large_cap_limits == [4]


async def test_own_symbols_that_fill_the_cap_leave_no_room_for_large_caps(tmp_path):
    market_data = StubMarketData(
        frames=_short_frames("AAA", "BBB", "CCC"), large_caps=["AAPL"]
    )
    service = _service(
        tmp_path,
        market_data=market_data,
        universe=["AAA", "BBB", "CCC"],
        settings=ScreeningSettings(universe_max=2),
    )

    run = await service.run_screen("bullish")

    assert {call[0] for call in market_data.calls} == {"AAA", "BBB"}
    assert market_data.large_cap_limits == []
    assert run.universe.used == "local"
    assert run.universe.symbols_local == 2
    assert run.universe.symbols_large_cap == 0
    assert run.universe.note is not None
    assert "SCR_UNIVERSE_MAX" in run.universe.note


async def test_large_cap_the_user_already_loaded_counts_as_their_own(tmp_path):
    market_data = StubMarketData(
        frames=_short_frames("AAPL", "MSFT"), large_caps=["AAPL", "MSFT"]
    )
    service = _service(tmp_path, market_data=market_data, universe=["MSFT"])

    run = await service.run_screen("bullish")

    assert [call[0] for call in market_data.calls].count("MSFT") == 1
    assert run.universe.symbols_local == 1
    assert run.universe.symbols_large_cap == 1
    assert market_data.auto_loaded == {"AAPL"}


async def test_large_caps_that_are_all_loaded_already_add_nothing(tmp_path):
    market_data = StubMarketData(
        frames=_short_frames("MSFT", "BRK.B"), large_caps=["MSFT", "BRK-B"]
    )
    service = _service(tmp_path, market_data=market_data, universe=["MSFT", "BRK.B"])

    run = await service.run_screen("bullish")

    assert run.universe == ScreenUniverse(
        requested="combined",
        used="local",
        symbols_local=2,
        symbols_large_cap=0,
        note=(
            "You had already loaded every large cap from Yahoo's stock screener, "
            "so none were added."
        ),
    )


async def test_class_share_spelled_two_ways_is_screened_once(tmp_path):
    """Yahoo's screener says BRK-B; the user may have loaded BRK.B."""
    market_data = StubMarketData(
        frames=_short_frames("BRK.B", "AAPL"), large_caps=["BRK-B", "AAPL"]
    )
    service = _service(tmp_path, market_data=market_data, universe=["BRK.B"])

    run = await service.run_screen("bullish")

    assert sorted(call[0] for call in market_data.calls) == ["AAPL", "BRK.B"]
    assert run.symbols_screened == 2
    assert run.universe.symbols_local == 1
    assert run.universe.symbols_large_cap == 1


@pytest.mark.parametrize(
    ("universe", "large_caps_note"),
    [
        ("local", ""),
        (
            "combined",
            " Your own symbols fill the limit of 2 (SCR_UNIVERSE_MAX), so no large "
            "caps were added.",
        ),
    ],
)
async def test_own_symbols_past_the_cap_are_reported(
    tmp_path, universe, large_caps_note
):
    service = _service(
        tmp_path,
        market_data=StubMarketData(frames=_short_frames("AAA", "BBB")),
        universe=["AAA", "BBB", "CCC", "DDD", "EEE"],
        settings=ScreeningSettings(universe_max=2),
    )

    run = await service.run_screen("bullish", universe)

    assert run.universe.symbols_local == 2
    assert run.universe.note == (
        "You have loaded 5 symbols, and one run screens at most 2 "
        "(SCR_UNIVERSE_MAX). The last 3 by name were left out." + large_caps_note
    )


async def test_local_universe_never_asks_yahoo(tmp_path):
    market_data = StubMarketData(
        frames=_short_frames("ZETA", "AAPL"), large_caps=["AAPL"]
    )
    service = _service(tmp_path, market_data=market_data, universe=["ZETA"])

    runs = await service.run_all_screens(universe="local")

    assert market_data.large_cap_limits == []
    assert [call[0] for call in market_data.calls] == ["ZETA"]
    assert runs["bullish"].universe == ScreenUniverse(
        requested="local", used="local", symbols_local=1, symbols_large_cap=0
    )


@pytest.mark.parametrize(
    ("error", "what_happened"),
    [
        pytest.param(RuntimeError("screener down"), "failed", id="error"),
        pytest.param(None, "returned no symbols", id="empty-reply"),
    ],
)
async def test_no_large_caps_falls_back_to_own_symbols_and_says_why(
    tmp_path, error, what_happened, caplog
):
    market_data = StubMarketData(
        frames=_short_frames("ZETA"), large_caps=[], large_caps_error=error
    )
    service = _service(tmp_path, market_data=market_data, universe=["ZETA"])

    with caplog.at_level("WARNING"):
        run = await service.run_screen("bullish")

    assert [call[0] for call in market_data.calls] == ["ZETA"]
    assert run.symbols_screened == 1
    assert run.universe.requested == "combined"
    assert run.universe.used == "local"
    assert run.universe.symbols_large_cap == 0
    assert run.universe.note == (
        f"Yahoo's stock screener {what_happened}, so only your own loaded "
        "symbols were screened."
    )
    if error is not None:
        assert any("screener down" in str(r.exc_info) for r in caplog.records)


async def test_failed_yahoo_screen_with_no_own_symbols_screens_nothing(tmp_path):
    market_data = StubMarketData(
        frames={}, large_caps_error=RuntimeError("screener down")
    )
    service = _service(tmp_path, market_data=market_data, universe=[])

    run = await service.run_screen("bullish")

    assert run.symbols_screened == 0
    assert run.universe.used == "local"
    assert run.universe.note is not None


async def test_unknown_universe_raises_value_error(tmp_path):
    market_data = _market_data()
    service = _service(tmp_path, market_data=market_data)

    with pytest.raises(ValueError, match="sp500"):
        await service.run_screen("bullish", universe="sp500")  # ty: ignore[invalid-argument-type]  # bad input on purpose
    with pytest.raises(ValueError, match="sp500"):
        await service.run_all_screens(universe="sp500")  # ty: ignore[invalid-argument-type]  # bad input on purpose
    assert market_data.calls == []


async def test_large_caps_a_screen_loaded_never_become_the_local_universe(tmp_path):
    """The trap: fetching history registers a symbol in `md_stocks`, so the
    large caps one combined run loads must not look like the user's own on
    the next run. Uses the real `MarketDataService` over SQLite, with a fake
    Yahoo behind it."""
    engine = _engine(tmp_path)

    def fake_history(symbol, start, end, interval="1d"):
        days = pd.date_range(start, end - timedelta(days=1), freq="B", name="Date")
        return pd.DataFrame(
            {"Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.0, "Volume": 1000},
            index=days,
        )

    market_data = MarketDataService(
        engine,
        Cache(settings=CacheSettings(sqlite_path=str(tmp_path / "cache.db"))),
        YFinanceFetcher(
            history_fn=fake_history,
            large_caps_fn=lambda limit: ["AAPL", "MSFT", "NVDA"],
        ),
        MoverFetcher(),
        calendar=lambda start, end: [
            day.date() for day in pd.date_range(start, end, freq="B")
        ],
    )
    service = ScreeningService(
        engine, market_data, settings=ScreeningSettings(universe_max=3)
    )
    await market_data.get_price_history("ZETA", None, None)

    first = await service.run_screen("bullish")
    assert first.symbols_failed == 0
    assert (first.universe.symbols_local, first.universe.symbols_large_cap) == (1, 2)

    # `local` still means the one symbol the user loaded.
    local = await service.run_screen("bullish", universe="local")
    assert local.symbols_screened == 1

    # A symbol the user adds later is not cut off by the cap: it takes a
    # large cap's place.
    await market_data.get_price_history("YARN", None, None)
    second = await service.run_screen("bullish")
    assert second.symbols_screened == 3
    assert (second.universe.symbols_local, second.universe.symbols_large_cap) == (2, 1)

    # Once the user fetches a large cap themselves, it is theirs.
    await market_data.get_price_history("AAPL", None, None)
    local = await service.run_screen("bullish", universe="local")
    assert local.symbols_screened == 3
    assert local.universe.symbols_local == 3


# ---------------------------------------------------------------------------
# get_last_run: tell "never run" from "ran, and nothing qualified"
# ---------------------------------------------------------------------------


async def test_a_run_with_no_match_hides_older_results_and_is_recorded(tmp_path):
    service = _seeded_service(tmp_path, n_bullish_rows=0)
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    with session_scope(service._session_factory) as session:
        replace_screen_snapshot(session, "bullish", yesterday, _bullish_rows(1))

    assert [r.symbol for r in await service.get_bullish()] == ["SYM0"]
    assert await service.get_last_run("bearish") is None

    service._market_data = StubMarketData({"SHORT": _short_frame()})  # ty: ignore[invalid-assignment]  # duck-typed stub
    service._universe_fn = lambda: ["SHORT"]
    await service.run_screen("bullish", "local")

    assert await service.get_bullish() == []
    assert (await service.get_all()).bullish == []
    last_run = await service.get_last_run("bullish")
    assert last_run == LastRun(
        date_analyzed=date.today().isoformat(), symbols_qualified=0
    )


async def test_a_symbol_without_bars_counts_as_failed(tmp_path):
    frames = {"BULL": _bullish_frame(), "EMPTY": pd.DataFrame()}
    service = _service(
        tmp_path, market_data=StubMarketData(frames), universe=list(frames)
    )

    run = await service.run_screen("bullish", "local")

    assert (run.symbols_screened, run.symbols_failed) == (2, 1)
    assert [r.symbol for r in await service.get_bullish()] == ["BULL"]


async def test_a_run_that_loads_no_prices_is_not_recorded(tmp_path):
    service = _service(tmp_path, universe=["ERR"])

    await service.run_screen("bullish", "local")

    assert await service.get_last_run("bullish") is None
