"""Tool schemas list the values of every parameter that has a fixed set of them. The
lists must be the ones the code accepts, and checking a value stays the service's job.
"""

import pytest
from fastmcp import Client, FastMCP

pytest.importorskip("sklearn")
pytest.importorskip("vectorbt")

from maverick.backtesting import engine, optimization, tools  # noqa: E402
from maverick.backtesting.config import BacktestingSettings  # noqa: E402
from maverick.backtesting.service import BacktestingService  # noqa: E402
from maverick.backtesting.strategies.ml.adaptive import (  # noqa: E402
    ADAPTATION_METHODS,
)
from maverick.backtesting.strategies.ml.ensemble import WEIGHTING_METHODS  # noqa: E402
from maverick.backtesting.strategies.templates import STRATEGY_TEMPLATES  # noqa: E402

STRATEGIES = list(STRATEGY_TEMPLATES)
TUNABLE = list(optimization._SUPPORTED_STRATEGIES)
MODELS = ["random_forest"]

FIXED_VALUES = {
    ("run_backtest", "strategy"): STRATEGIES,
    ("monte_carlo_simulation", "strategy"): STRATEGIES,
    ("backtest_portfolio", "strategy"): STRATEGIES,
    ("compare_strategies", "strategies"): STRATEGIES,
    ("create_strategy_ensemble", "base_strategies"): STRATEGIES,
    ("optimize_strategy", "strategy"): TUNABLE,
    ("walk_forward_analysis", "strategy"): TUNABLE,
    ("optimize_strategy", "optimization_metric"): list(engine._METRIC_FUNCS),
    ("optimize_strategy", "optimization_level"): list(optimization._LEVELS),
    ("run_ml_strategy_backtest", "strategy_type"): [
        "ml_predictor",
        "regime_aware",
        "ensemble",
        "adaptive",
        "online_learning",
    ],
    ("run_ml_strategy_backtest", "model_type"): MODELS,
    ("run_ml_strategy_backtest", "adaptation_method"): list(ADAPTATION_METHODS),
    ("train_ml_predictor", "model_type"): MODELS,
    ("analyze_market_regimes", "method"): ["hmm", "kmeans", "threshold"],
    ("create_strategy_ensemble", "weighting_method"): list(WEIGHTING_METHODS),
}


class _MarketData:
    def __init__(self, frame):
        self._frame = frame

    async def get_price_history(self, symbol, start, end):
        return self._frame


def _listed(schema: dict) -> list[str] | None:
    """The `enum` of a parameter, wherever `list[...]` and `| None` put it."""
    if "enum" in schema:
        return schema["enum"]
    for part in (*schema.get("anyOf", []), schema.get("items", {})):
        if part and (found := _listed(part)):
            return found
    return None


@pytest.fixture
def mcp(ohlcv):
    tools.configure(
        BacktestingService(
            _MarketData(ohlcv),  # ty: ignore[invalid-argument-type]
            settings=BacktestingSettings(),
        )
    )
    server = FastMCP("test")
    tools.register(server)
    yield server
    tools.configure(None)  # ty: ignore[invalid-argument-type]


async def test_schemas_list_the_accepted_values(mcp):
    async with Client(mcp) as client:
        schemas = {tool.name: tool.input_schema for tool in await client.list_tools()}

    listed = {
        (name.removeprefix("backtesting_"), parameter): values
        for name, schema in schemas.items()
        for parameter, details in schema["properties"].items()
        if (values := _listed(details))
    }
    assert listed == FIXED_VALUES


@pytest.mark.parametrize(
    ("tool", "parameter"),
    [key for key in FIXED_VALUES if key[1] != "strategies"],
    ids="-".join,
)
async def test_an_unlisted_value_gets_the_usual_error_payload(mcp, tool, parameter):
    """The schema only informs. A strict type would make FastMCP refuse the call before
    the tool runs, and the caller would not get a `status`."""
    many = tool in ("backtest_portfolio", "create_strategy_ensemble")
    arguments = {
        **({"symbols": ["A"]} if many else {"symbol": "A"}),
        parameter: ["nope"] if parameter == "base_strategies" else "nope",
    }
    if parameter == "adaptation_method":
        arguments["strategy_type"] = "adaptive"

    async with Client(mcp) as client:
        result = await client.call_tool(f"backtesting_{tool}", arguments)

    assert result.data["status"] == "error"
    assert "nope" in result.data["error"]
