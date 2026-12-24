"""The 4 ML-strategy `backtesting_*` tool functions, split out of `tools.py` to keep both files
under the repo's 500-line-per-file cap. Import-safe on a base install (see `tools_support.py`'s
module docstring): `BacktestingService` is referenced only under `TYPE_CHECKING`.
"""

from __future__ import annotations

from typing import Any

from maverick.backtesting.tools_support import (
    AdaptationMethod,
    MLStrategyType,
    ModelType,
    RegimeMethod,
    StrategyName,
    WeightingMethod,
    require_service,
    success_payload,
)


async def backtesting_run_ml_strategy_backtest(
    symbol: str,
    strategy_type: MLStrategyType = "ml_predictor",
    start_date: str | None = None,
    end_date: str | None = None,
    initial_capital: float = 10000.0,
    train_ratio: float = 0.8,
    model_type: ModelType = "random_forest",
    n_estimators: int = 100,
    max_depth: int | None = None,
    learning_rate: float = 0.01,
    adaptation_method: AdaptationMethod = "gradient",
) -> dict[str, Any]:
    """Test a machine learning or combined strategy on the latest part of a price range.

    The first `train_ratio` of the days is for training and only the rest is traded,
    so `metrics`, `trades`, `equity_curve`, and `drawdown_series` cover the test days
    alone. `ml_metrics` has training details. Returns, drawdowns, and win rate are
    fractions. The series are cut to 60 points and `trades` to the first 20 of
    `trades_total`.

    For the strategies in backtesting_list_strategies use backtesting_run_backtest.
    To see only how a model fits, use backtesting_train_ml_predictor. To combine
    strategies that you choose, use backtesting_create_strategy_ensemble.

    Needs at least 200 daily prices, with 100 for training and 50 for testing, or it
    returns an error. The model is trained again on each call and is not saved.
    Trades pay a 0.1 percent fee and 0.1 percent slippage on each buy and sell by
    default. Prices come from Yahoo Finance and are saved in the local price cache.

    Args:
        symbol: Stock or ETF symbol, for example AAPL, SPY, or BRK.B.
        strategy_type: "ml_predictor" trades a random forest's forecast of 5-day
            moves above 2 percent. "regime_aware" switches between three SMA
            crossovers by market regime, the fastest in the weakest regime. Its
            averages start again at each switch, so it often makes no trades.
            "ensemble" is a weighted vote of a 10/20-day and a 5/15-day SMA
            crossover. It trades on a signal with more than half of the weight.
            Weights start equal, so both must agree. From day 60 of the test they
            follow recent Sharpe ratios, and the better one can then decide alone.
            "adaptive" (or "online_learning") trades a 10/20-day SMA crossover and
            changes both lengths every 10 days toward what scored better over the
            last 50. Default "ml_predictor".
        start_date: First day of prices as YYYY-MM-DD. Default: 730 days before
            end_date.
        end_date: Last day of prices as YYYY-MM-DD. Default: today.
        initial_capital: Starting cash in the price currency. Default 10000.
        train_ratio: Fraction of the days used for training, between 0 and 1.
            "adaptive" tunes in these days and goes on tuning in the test days.
            For "ensemble", which does not train, it only sets where testing
            starts. Default 0.8.
        model_type: Only "random_forest" is supported. For "ml_predictor".
        n_estimators: Number of trees, for "ml_predictor". More take longer. Default
            100.
        max_depth: Most levels in each tree, for "ml_predictor". Default: no limit.
        learning_rate: For "adaptive" with "gradient": how far the lengths move at
            each change. The default 0.01 often moves them by only a day or two
            in all; 0.1 moves them further.
        adaptation_method: For "adaptive". "gradient" moves each length toward the
            better score, and "random_search" tries a random change and keeps it if
            it scores better. Any other name is an error. Default "gradient".
    """
    try:
        service = require_service()
        result = await service.run_ml_strategy_backtest(
            symbol,
            strategy_type=strategy_type,
            start_date=start_date,
            end_date=end_date,
            initial_capital=initial_capital,
            train_ratio=train_ratio,
            model_type=model_type,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            adaptation_method=adaptation_method,
        )
        return success_payload(result)
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def backtesting_train_ml_predictor(
    symbol: str,
    start_date: str | None = None,
    end_date: str | None = None,
    model_type: ModelType = "random_forest",
    target_periods: int = 5,
    return_threshold: float = 0.02,
    n_estimators: int = 100,
    max_depth: int | None = None,
    min_samples_split: int = 2,
) -> dict[str, Any]:
    """Fit a random forest to one symbol's prices and report how it fits.

    Labels each day by the return over the next `target_periods` days: 2 (buy) above
    `return_threshold`, 0 (sell) below its negative, and 1 (hold) between. Returns
    `training_metrics` with `train_accuracy` (0 to 1), the number of samples and
    features, `target_distribution` (days per label), and `feature_importance`
    (shares that add up to 1).

    The model is not saved, and the tool returns no signals or forecasts. Use it to
    see which features matter and how many days fall under each label.
    `train_accuracy` is measured on the days the model learned from and is usually
    close to 1 with the default settings, so it does not show that the model
    predicts well. To test a model on days it has not seen, use
    backtesting_run_ml_strategy_backtest, which trains its own.

    Needs at least 200 daily prices, or it returns an error. Prices come from Yahoo
    Finance and are saved in the local price cache.

    Args:
        symbol: Stock or ETF symbol, for example AAPL, SPY, or BRK.B.
        start_date: First day of prices as YYYY-MM-DD. Default: 730 days before
            end_date.
        end_date: Last day of prices as YYYY-MM-DD. Default: today.
        model_type: Only "random_forest" is supported.
        target_periods: Trading days ahead that each label looks. Default 5.
        return_threshold: Return that counts as a buy or, when negative, a sell, as
            a fraction. Default 0.02 (2 percent).
        n_estimators: Number of trees. More take longer. Default 100.
        max_depth: Most levels in each tree. Default: no limit.
        min_samples_split: Fewest samples a tree node needs before it can split, at
            least 2. Default 2.
    """
    try:
        service = require_service()
        result = await service.train_ml_predictor(
            symbol,
            start_date=start_date,
            end_date=end_date,
            model_type=model_type,
            target_periods=target_periods,
            return_threshold=return_threshold,
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
        )
        return success_payload(result)
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def backtesting_analyze_market_regimes(
    symbol: str,
    start_date: str | None = None,
    end_date: str | None = None,
    method: RegimeMethod = "hmm",
    n_regimes: int = 3,
    lookback_period: int = 50,
) -> dict[str, Any]:
    """Sort a symbol's past days into market regimes and report the current one.

    Returns `current_regime` as a number, `regime_names`, the percent of days (0 to
    100) in each regime, average length in trading days, number of switches, and the
    last 20 days with probabilities.

    - "hmm" (a Gaussian mixture, not a true hidden Markov model) and "kmeans" find
      groups of similar days and number them by average daily return over 20 days, 0
      being the lowest. A group is named bull above 0.1 percent a day, bear below
      minus 0.1, and sideways in between, so two groups can have the same direction.
    - "threshold" applies fixed rules to the 20-day trend and volatility: 0 is
      falling and volatile, 2 is rising and calm, and 1 is anything else.

    If the range is too short to find groups, "threshold" is used instead: `method`
    says so and `note` says why. Groups differ from one symbol or date range to the
    next. To test trades based on regimes, use backtesting_run_ml_strategy_backtest
    with "regime_aware". Prices come from Yahoo Finance and are saved in the local
    price cache.

    Args:
        symbol: Stock or ETF symbol, for example AAPL, SPY, or BRK.B.
        start_date: First day of prices as YYYY-MM-DD. Default: 365 days before
            end_date.
        end_date: Last day of prices as YYYY-MM-DD. Default: today.
        method: "hmm", "kmeans", or "threshold". Any other name is an error. Default
            "hmm".
        n_regimes: Number of regimes, at least 2. "threshold" gives at most three,
            and with 2 its regime 1 is every day that is not falling and volatile.
            Default 3.
        lookback_period: Trading days of prices used to sort each day. Use at least
            20. The range must hold 50 more days than this, and 60 more for "hmm" or
            "kmeans" with 3 regimes. Default 50.
    """
    try:
        service = require_service()
        result = await service.analyze_market_regimes(
            symbol,
            start_date=start_date,
            end_date=end_date,
            method=method,
            n_regimes=n_regimes,
            lookback_period=lookback_period,
        )
        return success_payload(result)
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def backtesting_create_strategy_ensemble(
    symbols: list[str],
    base_strategies: list[StrategyName] | None = None,
    weighting_method: WeightingMethod = "performance",
    start_date: str | None = None,
    end_date: str | None = None,
    initial_capital: float = 10000.0,
) -> dict[str, Any]:
    """Test a weighted vote of several rule-based strategies on up to five symbols.

    Buys or sells when strategies with more than half of the weight give the same
    signal on the same day. Returns `ensemble_summary` (average return and number of
    trades), `individual_results` with metrics, trades, and weights for each symbol,
    and `skipped_symbols` with reasons. Returns, drawdowns, and weights are
    fractions. `final_strategy_weights` and `strategy_performance_analysis` describe
    only the last symbol tested.

    Use this to trade strategies together. To rank them separately use
    backtesting_compare_strategies. To test one strategy on more than five symbols
    use backtesting_backtest_portfolio.

    Nothing is saved, so other tools cannot use the ensemble. Symbols after the
    first five, with fewer than 100 daily prices, or with no data are skipped, and
    the call fails only if none is left. Trades pay a 0.1 percent fee and 0.1
    percent slippage on each buy and sell by default. Prices come from Yahoo Finance
    and are saved in the local price cache.

    Args:
        symbols: Stock or ETF symbols, for example ["AAPL", "MSFT", "SPY"]. Only the
            first five are tested.
        base_strategies: Strategy names from backtesting_list_strategies, each used
            with its default settings. An unknown or repeated name is an error.
            Default: sma_cross, rsi, and macd.
        weighting_method: "performance" favors strategies with a better recent Sharpe
            ratio, "volatility" favors steadier ones, and "equal" treats them alike.
            Any other name is an error. Weights are reset every 20 trading days from
            the last 50. Default "performance".
        start_date: First day of prices as YYYY-MM-DD. Default: 365 days before
            end_date.
        end_date: Last day of prices as YYYY-MM-DD. Default: today.
        initial_capital: Starting cash for each symbol in the price currency.
            Default 10000.
    """
    try:
        service = require_service()
        result = await service.create_strategy_ensemble(
            symbols,
            base_strategies=base_strategies,
            weighting_method=weighting_method,
            start_date=start_date,
            end_date=end_date,
            initial_capital=initial_capital,
        )
        return success_payload(result)
    except Exception as exc:
        return {"status": "error", "error": str(exc)}
