"""The service runs heavy computation in worker threads, so the event loop (and with
it every other MCP tool) keeps answering, and the time limit returns on time.
"""

import asyncio
import threading
import time
from typing import Any

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("vectorbt")

from maverick.backtesting import analysis, engine  # noqa: E402
from maverick.backtesting.config import BacktestingSettings  # noqa: E402
from maverick.backtesting.service import BacktestingService  # noqa: E402
from maverick.backtesting.strategies.ml.adaptive import AdaptiveStrategy  # noqa: E402
from maverick.backtesting.strategies.ml.ensemble import StrategyEnsemble  # noqa: E402
from maverick.backtesting.strategies.ml.ml_predictor import MLPredictor  # noqa: E402
from maverick.backtesting.strategies.ml.regime_detector import (  # noqa: E402
    MarketRegimeDetector,
)

LIMIT_SECONDS = 0.5
SLOW_SECONDS = 10.0  # or until the test lets go, which it does at once


class _MarketData:
    def __init__(self, frame):
        self._frame = frame
        self.threads: set[int] = set()

    async def get_price_history(self, symbol, start, end):
        self.threads.add(threading.get_ident())
        return self._frame


def _service(market_data: Any, seconds: float = 120.0) -> BacktestingService:
    return BacktestingService(
        market_data, settings=BacktestingSettings(analysis_timeout_seconds=seconds)
    )


_WALK_DATES = {"start_date": "2022-01-01", "end_date": "2024-01-01"}


@pytest.mark.parametrize(
    ("owner", "name", "call"),
    [
        (engine, "run_backtest", lambda s: s.run_backtest("A")),
        (engine, "run_backtest", lambda s: s.compare_strategies("A")),
        (engine, "run_backtest", lambda s: s.backtest_portfolio(["A", "B"])),
        (engine, "optimize_parameters", lambda s: s.optimize_strategy("A")),
        (
            engine,
            "optimize_parameters",
            lambda s: s.walk_forward_analysis("A", **_WALK_DATES),
        ),
        (
            analysis,
            "monte_carlo_simulation",
            lambda s: s.monte_carlo_simulation("A"),
        ),
        (MLPredictor, "train", lambda s: s.run_ml_strategy_backtest("A")),
        (MLPredictor, "train", lambda s: s.train_ml_predictor("A")),
        (
            AdaptiveStrategy,
            "generate_signals",
            lambda s: s.run_ml_strategy_backtest("A", strategy_type="adaptive"),
        ),
        (
            MarketRegimeDetector,
            "fit_regimes",
            lambda s: s.run_ml_strategy_backtest("A", strategy_type="regime_aware"),
        ),
        (
            MarketRegimeDetector,
            "fit_regimes",
            lambda s: s.analyze_market_regimes("A"),
        ),
        (
            MarketRegimeDetector,
            "detect_current_regime",
            lambda s: s.analyze_market_regimes("A"),
        ),
        (
            StrategyEnsemble,
            "generate_signals",
            lambda s: s.create_strategy_ensemble(["A"]),
        ),
    ],
    ids=[
        "run_backtest",
        "compare_strategies",
        "backtest_portfolio",
        "optimize_strategy",
        "walk_forward",
        "monte_carlo",
        "ml_predictor",
        "train_ml_predictor",
        "ml_adaptive",
        "ml_regime_aware",
        "regimes_fit",
        "regimes_classify",
        "ensemble",
    ],
)
async def test_time_limit_returns_while_the_computation_still_runs(
    ohlcv, monkeypatch, owner, name, call
):
    # Compile the numba kernels first, or compiling could use up the short limit.
    await call(_service(_MarketData(ohlcv)))

    original = getattr(owner, name)
    computed_in: set[int] = set()
    let_go = threading.Event()

    def _slow(*args, **kwargs):
        if not computed_in:
            computed_in.add(threading.get_ident())
            let_go.wait(SLOW_SECONDS)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, _slow)
    market_data = _MarketData(ohlcv)
    service = _service(market_data, seconds=LIMIT_SECONDS)

    ticks = 0

    async def _other_work():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    other_work = asyncio.create_task(_other_work())
    started = time.perf_counter()
    try:
        with pytest.raises(ValueError, match="timed out after 0.5s"):
            await call(service)
        elapsed = time.perf_counter() - started
    finally:
        let_go.set()
        other_work.cancel()

    assert elapsed < SLOW_SECONDS / 2
    assert ticks >= 5
    # Prices, and so the database, stay on the event loop's own thread.
    assert market_data.threads == {threading.get_ident()}
    assert computed_in and threading.get_ident() not in computed_in


async def test_concurrent_calls_give_the_same_results_as_sequential_ones(ohlcv):
    service = _service(_MarketData(ohlcv))
    calls = [
        lambda: service.run_backtest("A", strategy="rsi"),
        lambda: service.run_backtest("A", strategy="macd"),
        lambda: service.compare_strategies("A"),
        lambda: service.optimize_strategy("A", strategy="bollinger"),
        lambda: service.optimize_strategy("A", optimization_metric="profit_factor"),
        lambda: service.run_ml_strategy_backtest("A", strategy_type="adaptive"),
        lambda: service.run_ml_strategy_backtest("A", n_estimators=10),
        lambda: service.create_strategy_ensemble(["A", "B"]),
    ]

    sequential = [await call() for call in calls]
    concurrent = await asyncio.gather(*(call() for call in calls + calls))

    dumped = [result.model_dump() for result in concurrent]
    assert dumped == [result.model_dump() for result in sequential] * 2
