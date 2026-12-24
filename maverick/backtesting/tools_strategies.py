"""The two `backtesting_*` tool functions that look up a strategy without running it, split out of
`tools.py` to keep it under the repo's 500-line-per-file cap. Import-safe on a base install (see
`tools_support.py`'s module docstring).
"""

from __future__ import annotations

from typing import Any

from maverick.backtesting.strategies.parser import StrategyParser
from maverick.backtesting.tools_support import require_service, success_payload


async def backtesting_list_strategies() -> dict[str, Any]:
    """List the 12 rule-based strategies you can backtest, with their parameters.

    Returns `available_strategies`, keyed by strategy name, with a description,
    `default_parameters`, and `optimization_ranges` (sample values for each
    parameter), and `categories`, which groups nine of them by type.

    Call this first when you need a strategy name for another backtest tool. Pass
    the key, such as sma_cross, and not the display name. If you have a trading idea
    in words, backtesting_parse_strategy picks the name for you.

    Not every tool takes every strategy or parameter:
    backtesting_optimize_strategy and backtesting_walk_forward_analysis accept only
    sma_cross, rsi, macd, bollinger, and momentum, and a parameter that a tool has
    no input for, such as `ma_period`, keeps its default. The `strategy_type`
    values of backtesting_run_ml_strategy_backtest are a separate set, although some
    names are the same.

    The list is built in. The call uses no network and no database.
    """
    try:
        service = require_service()
        result = await service.list_strategies()
        return success_payload(result)
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def backtesting_parse_strategy(description: str) -> dict[str, Any]:
    """Turn a trading idea in plain words into a strategy name and parameters.

    It only translates the text and does not run a backtest. Pass the
    `strategy_type` it returns as `strategy` to backtesting_run_backtest, with the
    parameters that tool has inputs for. If you already know the strategy, take its
    parameters from backtesting_list_strategies.

    Returns `success`, `strategy` (`strategy_type` and `parameters`), `method`, and
    `message`. Unlike the other backtest tools it has no `status` field, except
    `status` "error" when the call fails.

    If the server has a language model provider set up, the text is sent to that
    provider, on the user's own account, and `method` is "llm". If not, or if the
    model's answer cannot be read, local keyword matching is used and `method` is
    "simple_degraded". Keyword matching is rough. It can miss numbers, and for text
    it does not recognize it returns momentum with default parameters and still says
    `success` true, so compare the result with the text before you use it.
    `success` is false when the model's answer names an unknown strategy or leaves
    out a parameter; `message` then says which, and nothing is filled in.

    Args:
        description: The idea, with the indicator and its numbers, for example "Buy
            when the 10-day SMA crosses above the 50-day SMA".
    """
    try:
        parser = StrategyParser()
        config = await parser.parse_with_llm(description)
        method = config.pop("method", "simple_degraded")
        if parser.validate_strategy(config):
            return {
                "success": True,
                "strategy": config,
                "method": method,
                "message": f"Successfully parsed as {config['strategy_type']} strategy",
            }
        return {
            "success": False,
            "strategy": config,
            "method": method,
            "message": (
                "Could not fully parse the strategy: "
                f"{parser.explain_invalid(config)}. No defaults were filled in."
            ),
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}
