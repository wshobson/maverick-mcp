"""MCP tool registrations for backtesting. Top layer: imports service and below.

**The phase's availability contract.** `service.py` (transitively, via `engine`/`analysis`/
`strategies.signals`/`strategies.ml.*`) imports `vectorbt`/`sklearn` at module top level. This
module -- and `tools_support.py`/`tools_ml.py`/`tools_strategies.py`, which it composes -- must
import cleanly on a base install with zero backtesting extras, so none of them ever imports
`maverick.backtesting.service` (or anything that imports it) at module level; `BacktestingService`
is referenced only under `TYPE_CHECKING` (`from __future__ import annotations` keeps the
`configure(service: BacktestingService)` hint a lazy string). `register()` probes for the extra
via `tools_support.backtesting_extra_available()` (re-exported here as `_backtesting_extra_available`
so tests can `monkeypatch.setattr(tools, "_backtesting_extra_available", ...)` to simulate the
extra's absence without needing to actually uninstall vectorbt) and registers zero tools with one
clear warning log if it's missing -- the base install must boot with no traceback.

**readOnlyHint.** All 12 tools are marked `readOnlyHint=True`: grepping the legacy
`maverick_mcp/api/routers/backtesting.py` for every surviving tool finds zero persistence call
sites (see `service.py`'s module docstring), so none of these tools mutate server-side state --
they only fetch market data and compute.

**openWorldHint.** `True` for every tool that can call an outside service (Yahoo prices, or the
configured LLM provider for `backtesting_parse_strategy`). Only `backtesting_list_strategies` is
local.

Tool functions 8-11 (the ML-strategy tools) live in `tools_ml.py`, and the two that look up a
strategy without running it in `tools_strategies.py`, split out to keep this file under the
repo's 500-line-per-file cap; `register()` below still registers all 12.

**Tool 12, `backtesting_parse_strategy`,** is unlike the other 11: it needs no
`BacktestingService`/`vectorbt` at all (`strategies.parser.StrategyParser` is pure-Python plus,
optionally, `platform.llm`). It still registers only under this same `[backtesting]`-extra guard
(not unconditionally) per the phase 7 decision log, for one registration surface consistent with
the rest of this domain's tools rather than a second bespoke guard for one tool.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from fastmcp import FastMCP

from maverick.backtesting.tools_ml import (
    backtesting_analyze_market_regimes,
    backtesting_create_strategy_ensemble,
    backtesting_run_ml_strategy_backtest,
    backtesting_train_ml_predictor,
)
from maverick.backtesting.tools_strategies import (
    backtesting_list_strategies,
    backtesting_parse_strategy,
)
from maverick.backtesting.tools_support import (
    LOCAL_READ_ONLY_ANNOTATIONS,
    READ_ONLY_ANNOTATIONS,
    OptimizationLevel,
    OptimizationMetric,
    StrategyName,
    TunableStrategyName,
    configure,
    success_payload,
)
from maverick.backtesting.tools_support import (
    backtesting_extra_available as _backtesting_extra_available,
)
from maverick.backtesting.tools_support import (
    require_service as _require_service,
)

if TYPE_CHECKING:
    from maverick.backtesting.service import BacktestingService  # noqa: F401

__all__ = ["configure", "register"]

logger = logging.getLogger(__name__)


async def backtesting_run_backtest(
    symbol: str,
    strategy: StrategyName = "sma_cross",
    start_date: str | None = None,
    end_date: str | None = None,
    initial_capital: float = 10000.0,
    fast_period: int | None = None,
    slow_period: int | None = None,
    period: int | None = None,
    oversold: float | None = None,
    overbought: float | None = None,
    signal_period: int | None = None,
    std_dev: float | None = None,
    lookback: int | None = None,
    threshold: float | None = None,
    z_score_threshold: float | None = None,
    breakout_factor: float | None = None,
) -> dict[str, Any]:
    """Test one rule-based strategy on one symbol's past daily prices.

    Returns `metrics`, `trades`, `equity_curve`, `drawdown_series`, and `analysis`
    (an A to F grade with notes from fixed rules). Returns, drawdowns, and win rate
    are fractions (0.15 is 15 percent), and `max_drawdown` is zero or negative.
    `pnl`, `avg_win`, `avg_loss`, and `expectancy` are in the price currency. The
    series are cut to 60 points and `trades` to the first 20 of `trades_total`.

    Trades are long only, use all the cash, and fill at the close on the day of the
    signal, with a 0.1 percent fee and 0.1 percent slippage on each buy and sell by
    default. Settings the strategy does not use are ignored without a warning.
    Prices come from Yahoo Finance and are saved in the local price cache. Results
    describe the past and do not predict returns.

    To rank strategies use backtesting_compare_strategies, to tune settings use
    backtesting_optimize_strategy, for several symbols use
    backtesting_backtest_portfolio, and for machine learning use
    backtesting_run_ml_strategy_backtest.

    Args:
        symbol: Stock or ETF symbol, for example AAPL, SPY, or BRK.B.
        strategy: Strategy name from backtesting_list_strategies, such as "rsi".
            Default "sma_cross".
        start_date: First day of prices as YYYY-MM-DD. Default: 365 days before
            end_date. Indicators see no earlier prices, so the first trades come
            only after their warm-up.
        end_date: Last day of prices as YYYY-MM-DD. Default: today.
        initial_capital: Starting cash in the price currency. Default 10000.
        fast_period: Fast average length in days, for sma_cross (default 10),
            ema_cross (12), macd (12), and ensemble (10).
        slow_period: Slow average length in days, for sma_cross (default 20),
            ema_cross (26), macd (26), and ensemble (20).
        period: Indicator length in days, for rsi (default 14) and bollinger (20).
        oversold: RSI level, 0 to 100. rsi buys when RSI falls below it. Default 30.
        overbought: RSI level, 0 to 100. rsi sells when RSI rises above it. Default
            70.
        signal_period: Signal line length in days, for macd. Default 9.
        std_dev: Band width in standard deviations, for bollinger. Default 2.
        lookback: Window in days, for momentum, breakout, and online_learning.
            Default 20.
        threshold: Price change as a fraction, for momentum (default 0.05) and
            regime_aware (0.02).
        z_score_threshold: Has no effect. No strategy uses it.
        breakout_factor: Has no effect. No strategy uses it.
    """
    try:
        service = _require_service()
        result = await service.run_backtest(
            symbol,
            strategy=strategy,
            start_date=start_date,
            end_date=end_date,
            initial_capital=initial_capital,
            fast_period=fast_period,
            slow_period=slow_period,
            period=period,
            oversold=oversold,
            overbought=overbought,
            signal_period=signal_period,
            std_dev=std_dev,
            lookback=lookback,
            threshold=threshold,
            z_score_threshold=z_score_threshold,
            breakout_factor=breakout_factor,
        )
        return success_payload(result)
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def backtesting_optimize_strategy(
    symbol: str,
    strategy: TunableStrategyName = "sma_cross",
    start_date: str | None = None,
    end_date: str | None = None,
    optimization_metric: OptimizationMetric = "sharpe_ratio",
    optimization_level: OptimizationLevel = "medium",
    top_n: int = 10,
) -> dict[str, Any]:
    """Find the parameter values that gave one strategy its best past result.

    Tests every combination in a fixed grid and returns `best_parameters`,
    `best_metric_value`, and `top_results`, where each row has the parameters, the
    chosen metric, total return, max drawdown, and number of trades. Returns and
    drawdowns are fractions, and drawdowns are zero or negative. Combinations that
    never traded rank last, so a best row with `total_trades` 0 means that nothing
    traded.

    "profit_factor" is gains divided by losses, so it can be null. Each row then has
    a `profit_factor_status`, and `best_metric_status` repeats that of the best row:
    "no_losses" (gains only, ranked first, ties not sorted), "finite" (a normal
    number), "no_realized_pnl" (all trades broke even), or "no_trades". For other
    metrics `best_metric_status` is null.

    The best values fit the period tested and may fail on other dates. Check them
    with backtesting_walk_forward_analysis, and get the trades and equity curve
    from backtesting_run_backtest. Both tools charge the same costs, by default a
    0.1 percent fee and 0.1 percent slippage on each buy and sell.

    You cannot supply your own grid. Finer grids and longer date ranges take longer.
    Prices come from Yahoo Finance and are saved in the local price cache.

    Args:
        symbol: Stock or ETF symbol, for example AAPL, SPY, or BRK.B.
        strategy: "sma_cross", "rsi", "macd", "bollinger", or "momentum". Any other
            name is an error. backtesting_list_strategies describes each one.
            Default "sma_cross".
        start_date: First day of prices as YYYY-MM-DD. Default: 730 days before
            end_date.
        end_date: Last day of prices as YYYY-MM-DD. Default: today.
        optimization_metric: What to rank by: "sharpe_ratio", "sortino_ratio",
            "calmar_ratio", "total_return", "max_drawdown" (smallest first),
            "win_rate", or "profit_factor". Any other name is an error. Default
            "sharpe_ratio".
        optimization_level: Grid size: "coarse" (4 to 12 combinations), "medium"
            (15 to 48), or "fine" (99 to 385). Any other name is an error. Default
            "medium".
        top_n: Most rows to return in `top_results`. Default 10.
    """
    try:
        service = _require_service()
        result = await service.optimize_strategy(
            symbol,
            strategy=strategy,
            start_date=start_date,
            end_date=end_date,
            optimization_metric=optimization_metric,
            optimization_level=optimization_level,
            top_n=top_n,
        )
        return success_payload(result)
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def backtesting_walk_forward_analysis(
    symbol: str,
    strategy: TunableStrategyName = "sma_cross",
    start_date: str | None = None,
    end_date: str | None = None,
    window_size: int = 252,
    step_size: int = 63,
) -> dict[str, Any]:
    """Test whether tuning a strategy on past prices helps on the prices that follow.

    Repeats two steps through the date range: pick the parameters with the best
    Sharpe ratio on 504 calendar days, then test them on the next `window_size`
    days. Returns the average return, Sharpe ratio, and drawdown of the test
    windows, `consistency` (the share of windows with a gain, 0 to 1), and one row
    per window with its parameters and results. Returns and drawdowns are fractions.

    Use it to check for overfitting after backtesting_optimize_strategy, which tunes
    on the whole range at once. To see how far luck in the trades could move a
    result, use backtesting_monte_carlo_simulation.

    A range of 504 days or less leaves nothing to test: the call succeeds with
    `periods_tested` 0. With the default sizes the test windows overlap, so they are
    not independent. The call stops with an error after 120 seconds; a larger
    `step_size` or a shorter range needs less time. Prices come from Yahoo Finance
    and are saved in the local price cache.

    Args:
        symbol: Stock or ETF symbol, for example AAPL, SPY, or BRK.B.
        strategy: "sma_cross", "rsi", "macd", "bollinger", or "momentum". Any other
            name is an error. backtesting_list_strategies describes each one.
            Default "sma_cross".
        start_date: First day of prices as YYYY-MM-DD. Default: 1095 days before
            end_date.
        end_date: Last day of prices as YYYY-MM-DD. Default: today.
        window_size: Length of each test window in calendar days, at least 1. The
            last windows are cut at end_date. Default 252.
        step_size: Calendar days between the starts of test windows, at least 1.
            Default 63.
    """
    try:
        service = _require_service()
        result = await service.walk_forward_analysis(
            symbol,
            strategy=strategy,
            start_date=start_date,
            end_date=end_date,
            window_size=window_size,
            step_size=step_size,
        )
        return success_payload(result)
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def backtesting_monte_carlo_simulation(
    symbol: str,
    strategy: StrategyName = "sma_cross",
    start_date: str | None = None,
    end_date: str | None = None,
    num_simulations: int = 1000,
    fast_period: int | None = None,
    slow_period: int | None = None,
    period: int | None = None,
) -> dict[str, Any]:
    """Estimate how much luck in the trades could change a backtest's result.

    Runs one backtest, then builds `num_simulations` new trade sequences by drawing
    its trades at random with replacement. Returns `expected_return`,
    `return_percentiles` and `drawdown_percentiles` (p5, p25, p50, p75, p95),
    `probability_profit`, and `var_95`, which is the p5 return. All are fractions,
    and drawdowns are zero or negative. The trades are not returned.

    Use it after backtesting_run_backtest, when you know the strategy trades. A
    backtest with no trades is an error, and a handful of trades gives a weak
    estimate. It only reshuffles trades from the tested period; to test on later
    prices use backtesting_walk_forward_analysis.

    The draws are not seeded, so numbers change a little between calls. Trades
    include a 0.1 percent fee and 0.1 percent slippage on each buy and sell by
    default. Prices come from Yahoo Finance and are saved in the local price cache.

    Args:
        symbol: Stock or ETF symbol, for example AAPL, SPY, or BRK.B.
        strategy: Strategy name from backtesting_list_strategies, such as "rsi".
            Default "sma_cross". Settings without an input here keep the
            strategy's defaults.
        start_date: First day of prices as YYYY-MM-DD. Default: 365 days before
            end_date.
        end_date: Last day of prices as YYYY-MM-DD. Default: today.
        num_simulations: Number of random sequences, at least 1. There is no upper
            limit, and more take longer. Default 1000.
        fast_period: Fast average length in days, for sma_cross (default 10),
            ema_cross (12), macd (12), and ensemble (10).
        slow_period: Slow average length in days, for sma_cross (default 20),
            ema_cross (26), macd (26), and ensemble (20).
        period: Indicator length in days, for rsi (default 14) and bollinger (20).
    """
    try:
        service = _require_service()
        result = await service.monte_carlo_simulation(
            symbol,
            strategy=strategy,
            start_date=start_date,
            end_date=end_date,
            num_simulations=num_simulations,
            fast_period=fast_period,
            slow_period=slow_period,
            period=period,
        )
        return success_payload(result)
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def backtesting_compare_strategies(
    symbol: str,
    strategies: list[StrategyName] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    """Rank several rule-based strategies on one symbol, each with default settings.

    Returns `rankings`, sorted by Sharpe ratio, with each strategy's total return,
    max drawdown, win rate, profit factor, number of trades, and A to F grade.
    Returns, drawdowns, and win rates are fractions. Drawdowns here are positive,
    while the other backtest tools give them as negative.

    Use it to choose which strategy to look at first. For the trades and equity
    curve, or other settings, use backtesting_run_backtest. To run strategies
    together as one, use backtesting_create_strategy_ensemble.

    A strategy that never trades has a Sharpe ratio of 0 and ranks above any with a
    negative one, so check `total_trades`. A strategy that cannot run is listed in
    `failed` and does not stop the others. Trades pay a 0.1 percent fee and 0.1
    percent slippage on each buy and sell by default. Prices come from Yahoo Finance
    and are saved in the local price cache.

    Args:
        symbol: Stock or ETF symbol, for example AAPL, SPY, or BRK.B.
        strategies: Strategy names from backtesting_list_strategies. Default:
            sma_cross, rsi, macd, bollinger, and momentum.
        start_date: First day of prices as YYYY-MM-DD. Default: 365 days before
            end_date.
        end_date: Last day of prices as YYYY-MM-DD. Default: today.
    """
    try:
        service = _require_service()
        result = await service.compare_strategies(
            symbol, strategies=strategies, start_date=start_date, end_date=end_date
        )
        return success_payload(result)
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def backtesting_backtest_portfolio(
    symbols: list[str],
    strategy: StrategyName = "sma_cross",
    start_date: str | None = None,
    end_date: str | None = None,
    initial_capital: float = 10000.0,
    position_size: float = 0.1,
    fast_period: int | None = None,
    slow_period: int | None = None,
    period: int | None = None,
) -> dict[str, Any]:
    """Test one strategy on several symbols separately and average the results.

    Returns `portfolio_metrics` (average total return and Sharpe ratio, the worst
    drawdown of any one symbol, and total trades), `individual_results`, which are
    like backtesting_run_backtest results without `analysis`, and `failed`, which
    lists symbols that could not be tested and why. Returns and drawdowns are
    fractions, and drawdowns are zero or negative.

    This does not simulate one account: each symbol has its own cash, and there is
    no combined equity curve or correlation. It tests the symbols you pass, not
    saved holdings, which are in portfolio_get_my_portfolio. For several strategies
    on one symbol use backtesting_compare_strategies.

    Every symbol adds up to 60 points for each series and 20 trades to the response,
    so long lists give large responses. Trades pay a 0.1 percent fee and 0.1 percent
    slippage on each buy and sell by default. Prices come from Yahoo Finance and are
    saved in the local price cache.

    Args:
        symbols: Stock or ETF symbols, for example ["AAPL", "MSFT", "SPY"].
        strategy: Strategy name from backtesting_list_strategies, such as "rsi".
            Default "sma_cross". Settings without an input here keep the
            strategy's defaults.
        start_date: First day of prices as YYYY-MM-DD. Default: 365 days before
            end_date.
        end_date: Last day of prices as YYYY-MM-DD. Default: today.
        initial_capital: Total cash in the price currency, before `position_size`
            is applied. Default 10000.
        position_size: Fraction of `initial_capital` that each symbol starts with.
            Default 0.1, which gives each one 1000. It changes trade amounts, not
            the returns.
        fast_period: Fast average length in days, for sma_cross (default 10),
            ema_cross (12), macd (12), and ensemble (10).
        slow_period: Slow average length in days, for sma_cross (default 20),
            ema_cross (26), macd (26), and ensemble (20).
        period: Indicator length in days, for rsi (default 14) and bollinger (20).
    """
    try:
        service = _require_service()
        result = await service.backtest_portfolio(
            symbols,
            strategy=strategy,
            start_date=start_date,
            end_date=end_date,
            initial_capital=initial_capital,
            position_size=position_size,
            fast_period=fast_period,
            slow_period=slow_period,
            period=period,
        )
        return success_payload(result)
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


_READ_ONLY_TOOLS = (
    (backtesting_run_backtest, "Run a strategy backtest"),
    (backtesting_optimize_strategy, "Optimize strategy parameters"),
    (backtesting_walk_forward_analysis, "Run a walk-forward test"),
    (backtesting_monte_carlo_simulation, "Simulate random trade outcomes"),
    (backtesting_compare_strategies, "Compare strategies on one symbol"),
    (backtesting_backtest_portfolio, "Backtest a strategy on several symbols"),
    (backtesting_run_ml_strategy_backtest, "Backtest a machine learning strategy"),
    (backtesting_train_ml_predictor, "Train a price move classifier"),
    (backtesting_analyze_market_regimes, "Find market regimes in price history"),
    (backtesting_create_strategy_ensemble, "Backtest a weighted strategy vote"),
    (backtesting_parse_strategy, "Convert a trading idea to a strategy"),
)

_LOCAL_READ_ONLY_TOOLS = ((backtesting_list_strategies, "List rule-based strategies"),)


def register(mcp: FastMCP) -> None:
    """Register all 12 `backtesting_*` tools, or zero of them with one clear warning log if the
    `[backtesting]` extra isn't installed -- the phase's availability contract. Never raises
    either way."""
    if not _backtesting_extra_available():
        logger.warning(
            "backtesting.tools: the '[backtesting]' extra is not installed (vectorbt missing); "
            "registering zero backtesting tools. Install with `uv sync --extra backtesting` to "
            "enable them."
        )
        return
    for fn, title in _READ_ONLY_TOOLS:
        mcp.tool(name=fn.__name__, title=title, annotations=READ_ONLY_ANNOTATIONS)(fn)
    for fn, title in _LOCAL_READ_ONLY_TOOLS:
        mcp.tool(
            name=fn.__name__, title=title, annotations=LOCAL_READ_ONLY_ANNOTATIONS
        )(fn)
