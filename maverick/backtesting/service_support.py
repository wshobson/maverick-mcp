"""Shared pure helpers for `service.py`/`service_ml.py`. Fourth layer: imports engine,
analysis, optimization, strategies, config, and types -- same tier as `service.py`, just without
a `MarketDataService` dependency (nothing here fetches).

Split out purely to break an import cycle: `service.py` defines `BacktestingService`, which
inherits `_ExtendedBacktestingMixin` from `service_ml.py` (to keep both files under the repo's
500-line-per-file cap); both need these functions, so they live in a third file neither of those
two needs to import from the other for. `SimpleMovingAverageStrategy` (also used by both) lives
here for the same reason -- see `service_ml.py`'s module docstring for what it is and why it's
net-new.
"""

import asyncio
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from functools import partial
from typing import Any

import pandas as pd

from maverick.backtesting import engine
from maverick.backtesting.strategies import signals as signal_dispatch
from maverick.backtesting.strategies import templates
from maverick.backtesting.strategies.base import Strategy
from maverick.backtesting.types import (
    BacktestMetrics,
    BacktestResult,
    SimpleBacktestMetrics,
)


class SimpleMovingAverageStrategy(Strategy):
    """Tools-tier SMA-crossover `Strategy` shim for the ML orchestration methods in
    `service_ml.py`. See that module's docstring for why this is net-new."""

    def __init__(self, parameters: dict[str, Any] | None = None) -> None:
        super().__init__(parameters or {"fast_period": 10, "slow_period": 20})

    @property
    def name(self) -> str:
        fast, slow = self.parameters["fast_period"], self.parameters["slow_period"]
        return f"SMA Crossover ({fast}/{slow})"

    @property
    def description(self) -> str:
        return "Simple moving average crossover strategy"

    def generate_signals(self, data: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        return signal_dispatch.generate_signals(data, "sma_cross", self.parameters)


class TemplateStrategy(Strategy):
    """`Strategy` wrapper around any real `STRATEGY_TEMPLATES` entry, dispatching signal
    generation through `strategies.signals.generate_signals` -- the same rule-based logic
    `run_backtest`/`compare_strategies` use. Built for `create_strategy_ensemble`'s base
    strategies: unlike `SimpleMovingAverageStrategy` (always SMA-crossover regardless of the
    requested label), this makes `"rsi"` run real RSI signal logic and `"macd"` run real MACD
    signal logic, each keeping its own template `name` -- so an ensemble's per-strategy weights
    and performance breakdown stay separately addressable instead of collapsing multiple
    differently-labeled base strategies onto one shared name."""

    def __init__(
        self, strategy_type: str, parameters: dict[str, Any] | None = None
    ) -> None:
        if strategy_type not in templates.STRATEGY_TEMPLATES:
            available = ", ".join(templates.STRATEGY_TEMPLATES)
            raise ValueError(
                f"Unknown ensemble base strategy: {strategy_type!r}. Available: {available}"
            )
        self.strategy_type = strategy_type
        super().__init__(
            parameters
            or dict(templates.STRATEGY_TEMPLATES[strategy_type]["parameters"])
        )

    @property
    def name(self) -> str:
        return str(templates.STRATEGY_TEMPLATES[self.strategy_type]["name"])

    @property
    def description(self) -> str:
        return str(templates.STRATEGY_TEMPLATES[self.strategy_type]["description"])

    def get_default_parameters(self) -> dict[str, Any]:
        """The selected template's own default parameters -- distinct from `self.parameters`,
        which may hold caller-supplied overrides. `Strategy.to_dict()` calls this method, so
        without this override it would report an empty `default_parameters` regardless of
        which template was selected."""
        return dict(templates.STRATEGY_TEMPLATES[self.strategy_type]["parameters"])

    def generate_signals(self, data: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        return signal_dispatch.generate_signals(
            data, self.strategy_type, self.parameters
        )


# Matches legacy `strategy_executor.py`'s `max_concurrent_strategies: int = 6` /
# `batch_processing.py`'s `run_parallel_backtests(max_workers: int = 6)` -- the discoverable
# "legacy effective parallelism" for `compare_strategies`/`backtest_portfolio`'s bounded
# concurrency (see `service.py`'s module docstring).
BATCH_CONCURRENCY = 6

# `StrategyOptimizer.walk_forward_analysis`'s hardcoded optimization-window constant (not exposed
# as a tool parameter in legacy either).
WALK_FORWARD_OPTIMIZATION_WINDOW_DAYS = 504


def resolve_dates(
    start_date: str | None, end_date: str | None, *, default_days: int
) -> tuple[date, date]:
    """Resolve `[start, end]` using each tool's own legacy default-lookback in `default_days`."""
    end = date.fromisoformat(end_date) if end_date else date.today()
    start = (
        date.fromisoformat(start_date)
        if start_date
        else end - timedelta(days=default_days)
    )
    return start, end


def merge_parameters(strategy: str, overrides: dict[str, Any]) -> dict[str, Any]:
    """`dict(STRATEGY_TEMPLATES[strategy]["parameters"])` (or `{}` for an unknown strategy)
    overridden by every non-`None` entry in `overrides` -- reproduces every legacy tool's
    "if strategy in STRATEGY_TEMPLATES: ... else: only provided params" two-branch parameter
    resolution."""
    if strategy in templates.STRATEGY_TEMPLATES:
        parameters = dict(templates.STRATEGY_TEMPLATES[strategy]["parameters"])
    else:
        parameters = {}
    for key, value in overrides.items():
        if value is not None:
            parameters[key] = value
    return parameters


def to_simple_metrics(metrics: BacktestMetrics) -> SimpleBacktestMetrics:
    """Project the simplified metrics, including undefined profit-factor status."""
    return SimpleBacktestMetrics(
        total_return=metrics.total_return,
        annual_return=metrics.annual_return,
        sharpe_ratio=metrics.sharpe_ratio,
        max_drawdown=metrics.max_drawdown,
        win_rate=metrics.win_rate,
        total_trades=metrics.total_trades,
        profit_factor=metrics.profit_factor,
        profit_factor_status=metrics.profit_factor_status,
    )


def signal_fn_for(strategy: str) -> "engine.SignalFn":
    """Closure matching `engine.SignalFn`'s `(frame, params) -> (entries, exits)` shape, bound to
    `strategy`. Not `functools.partial(generate_signals, strategy_type=strategy)`: that collides
    positionally with `generate_signals(frame, strategy_type, params)`'s signature and raises
    "multiple values for argument 'strategy_type'"."""

    def _fn(frame, params: dict[str, Any]):
        return signal_dispatch.generate_signals(frame, strategy, params)

    return _fn


# Not asyncio's default pool: the price cache reads its database there, and computations
# left running after a time limit must not take those threads.
_COMPUTE_THREADS = ThreadPoolExecutor(max_workers=4, thread_name_prefix="backtesting")


async def in_worker_thread(func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run a pure computation in a worker thread, so that the event loop keeps answering
    other calls and `BacktestingService._run`'s time limit returns on time.

    The thread itself cannot be cancelled: Python has no way to stop one. After the time
    limit the caller gets its error, but the step that was running goes on, using CPU and
    one of the threads above, until it ends, and its result is dropped. A step that had not
    started is cancelled.

    Safe because every computation builds its own strategies and portfolios, and price
    fetches (and with them the database sessions) stay on the event loop. What threads do
    share is vectorbt's cache locks, which are never taken in opposite orders.
    """
    return await asyncio.get_running_loop().run_in_executor(
        _COMPUTE_THREADS, partial(func, *args, **kwargs)
    )


async def gather_bounded(
    items: list[str], run_one: Callable[[str], Awaitable[BacktestResult]]
) -> tuple[list[BacktestResult], list[tuple[str, str]]]:
    """Run `run_one(item)` for every item under a shared `BATCH_CONCURRENCY`-bounded semaphore.
    An item whose call raises does not stop the others; it comes back in the second list as
    `(item, error message)` so callers can say what failed and why (eval b15). Both lists keep
    input order. Shared by `compare_strategies`/`backtest_portfolio` -- see `service.py`'s module
    docstring's "Concurrency" note; `create_strategy_ensemble` deliberately does not use this
    (stays sequential)."""
    sem = asyncio.Semaphore(BATCH_CONCURRENCY)

    async def _guarded(item: str) -> BacktestResult | str:
        try:
            async with sem:
                return await run_one(item)
        except Exception as exc:
            return str(exc) or type(exc).__name__

    raw = await asyncio.gather(*(_guarded(item) for item in items))
    results = [r for r in raw if isinstance(r, BacktestResult)]
    failures = [
        (item, r) for item, r in zip(items, raw, strict=True) if isinstance(r, str)
    ]
    return results, failures


def failure_reasons(failures: list[tuple[str, str]]) -> str:
    """`item: error; item: error`, for an error that names every failed item."""
    return "; ".join(f"{item}: {error}" for item, error in failures)


def generate_wf_summary(
    avg_return: float, avg_sharpe: float, consistency: float
) -> str:
    """Port of `StrategyOptimizer._generate_wf_summary`."""
    summary = f"Walk-forward analysis shows {avg_return * 100:.1f}% average return "
    summary += f"with Sharpe ratio of {avg_sharpe:.2f}. "
    summary += f"Strategy was profitable in {consistency * 100:.0f}% of periods. "

    if avg_sharpe >= 1.0 and consistency >= 0.7:
        summary += (
            "Results indicate robust performance across different market conditions."
        )
    elif avg_sharpe >= 0.5 and consistency >= 0.5:
        summary += "Results show moderate robustness with room for improvement."
    else:
        summary += "Results suggest the strategy may not be robust to changing market conditions."
    return summary
