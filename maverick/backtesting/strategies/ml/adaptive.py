"""Adaptive trading strategies: base parameter-adaptation strategy.

Ported from `maverick_mcp/backtesting/strategies/ml/adaptive.py`, which also
held `OnlineLearningStrategy` (now `online_learning.py`) and
`HybridAdaptiveStrategy` (now `hybrid_adaptive.py`) -- split out to stay
under this repo's 500-line-per-module cap; see the Task 6 report. No dead
code identified in any of the three: all three classes are exercised by
legacy `tests/test_ml_strategies.py` and re-exported from the package's
public `__all__`.

How it adapts: `generate_signals` walks through the bars in blocks of
`adaptation_frequency`. Before each block it scores the base strategy on the
last `lookback_period` bars before the block and moves the parameters, by a
finite-difference gradient step or by a random trial that is kept only when it
scores better. The block's signals then come from those parameters, so no bar
uses a later price. (The legacy version rebuilt every signal, past ones
included, from the last parameters, and never moved the SMA periods.)

One new seam, disclosed per the Task 6 determinism rule: `AdaptiveStrategy`
gained a trailing `random_state: int | None = None` constructor parameter.
Legacy `adapt_parameters_random_search` calls the *global* `np.random.normal`
with no way to inject a seed -- the only unseeded randomness source in the
adaptive.py split (the `SGDClassifier` in `OnlineLearningStrategy` already
hardcodes `random_state=42`, so it is deterministic by default with no seam
needed). When `random_state` is `None` (the default), behavior is
byte-for-byte identical to legacy: the method still draws from
`np.random.normal`. When a seed is supplied, perturbations are drawn from a
local `np.random.default_rng(random_state)` instead, so characterization
tests can pin `adapt_parameters_random_search` without touching global numpy
state.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd
from pandas import DataFrame, Series

from maverick.backtesting.strategies.base import Strategy

logger = logging.getLogger(__name__)

ADAPTATION_METHODS = ("gradient", "random_search")


class AdaptiveStrategy(Strategy):
    """Base class for adaptive strategies that adjust parameters based on performance."""

    def __init__(
        self,
        base_strategy: Strategy,
        adaptation_method: str = "gradient",
        learning_rate: float = 0.01,
        lookback_period: int = 50,
        adaptation_frequency: int = 10,
        parameters: dict[str, Any] | None = None,
        random_state: int | None = None,
    ):
        """Initialize adaptive strategy.

        Args:
            base_strategy: Base strategy to adapt
            adaptation_method: Method for parameter adaptation
            learning_rate: Learning rate for parameter updates
            lookback_period: Period for performance evaluation
            adaptation_frequency: How often to adapt parameters
            parameters: Additional parameters
            random_state: Optional seed for `adapt_parameters_random_search`'s
                perturbations. `None` (default) preserves legacy behavior --
                draws from the global `np.random` state.
        """
        super().__init__(parameters)
        if adaptation_method not in ADAPTATION_METHODS:
            raise ValueError(
                f"Unknown adaptation_method {adaptation_method!r}. "
                f"Use one of: {', '.join(ADAPTATION_METHODS)}"
            )
        self.base_strategy = base_strategy
        self.adaptation_method = adaptation_method
        self.learning_rate = learning_rate
        self.lookback_period = lookback_period
        self.adaptation_frequency = adaptation_frequency
        self.random_state = random_state
        self._rng = (
            np.random.default_rng(random_state) if random_state is not None else None
        )

        # Performance tracking
        self.performance_history = []
        self.parameter_history = []

        # Store original parameters for reference
        self.original_parameters = base_strategy.parameters.copy()

    @property
    def name(self) -> str:
        """Get strategy name."""
        return f"Adaptive({self.base_strategy.name})"

    @property
    def description(self) -> str:
        """Get strategy description."""
        return f"Adaptive version of {self.base_strategy.name} using {self.adaptation_method} method"

    def calculate_performance_metric(self, returns: Series) -> float:
        """Calculate performance metric for parameter adaptation.

        Args:
            returns: Strategy returns

        Returns:
            Performance score
        """
        if len(returns) == 0:
            return 0.0

        # Use Sharpe ratio as default performance metric
        if returns.std() == 0:
            return 0.0

        sharpe = returns.mean() / returns.std() * np.sqrt(252)
        return sharpe

    def adapt_parameters_gradient(self, gradients: dict[str, float]) -> None:
        """Adapt parameters using gradient-based method.

        Args:
            gradients: Gradient of performance with respect to each parameter
        """
        adaptable_params = self.get_adaptable_parameters()

        for param_name, param_info in adaptable_params.items():
            if param_name in self.base_strategy.parameters:
                current_value = self.base_strategy.parameters[param_name]

                # Calculate parameter update
                param_gradient = gradients[param_name] * self.learning_rate

                # Apply bounds and constraints
                min_val = param_info.get("min", current_value * 0.5)
                max_val = param_info.get("max", current_value * 2.0)
                step_size = param_info.get("step", abs(current_value) * 0.01)

                # Update parameter
                new_value = current_value + param_gradient * step_size
                new_value = max(min_val, min(max_val, new_value))

                self.base_strategy.parameters[param_name] = new_value

                logger.debug(
                    f"Adapted {param_name}: {current_value:.4f} -> {new_value:.4f}"
                )

    def adapt_parameters_random_search(self) -> None:
        """Move every adaptable parameter by a small random amount."""
        adaptable_params = self.get_adaptable_parameters()
        normal = self._rng.normal if self._rng is not None else np.random.normal

        # Try random perturbations and keep improvements
        for param_name, param_info in adaptable_params.items():
            if param_name in self.base_strategy.parameters:
                current_value = self.base_strategy.parameters[param_name]

                # Generate random perturbation
                min_val = param_info.get("min", current_value * 0.5)
                max_val = param_info.get("max", current_value * 2.0)

                # Small random step
                perturbation = normal(0, abs(current_value) * 0.1)
                new_value = current_value + perturbation
                new_value = max(min_val, min(max_val, new_value))

                # Store new value for trial; `adapt_parameters` judges it
                self.base_strategy.parameters[param_name] = new_value

    def get_adaptable_parameters(self) -> dict[str, dict]:
        """Get parameters that can be adapted.

        Returns:
            Dictionary of adaptable parameters with their constraints. `step` is
            how far a gradient of 1 moves the parameter at a learning rate of 1.
        """
        # Default adaptable parameters - can be overridden by subclasses
        return {
            "lookback_period": {"min": 5, "max": 200, "step": 1},
            "threshold": {"min": 0.001, "max": 0.1, "step": 0.001},
            "window": {"min": 5, "max": 100, "step": 1},
            "period": {"min": 5, "max": 200, "step": 1},
            "fast_period": {"min": 2, "max": 50, "step": 10},
            "slow_period": {"min": 5, "max": 200, "step": 20},
        }

    def usable_parameters(self, parameters: dict[str, Any]) -> dict[str, Any]:
        """`parameters` as the base strategy gets them: whole-number periods, the
        fast one below the slow one. The adapted values themselves stay
        fractional, so that small steps add up."""
        usable = {
            name: round(value)
            if isinstance(self.original_parameters.get(name), int)
            else value
            for name, value in parameters.items()
        }
        if "fast_period" in usable and "slow_period" in usable:
            usable["slow_period"] = max(
                usable["slow_period"], usable["fast_period"] + 1
            )
        return usable

    def _base_signals(
        self, data: DataFrame, parameters: dict[str, Any]
    ) -> tuple[Series, Series]:
        adapted = self.base_strategy.parameters
        self.base_strategy.parameters = self.usable_parameters(parameters)
        try:
            return self.base_strategy.generate_signals(data)
        finally:
            self.base_strategy.parameters = adapted

    def trailing_performance(
        self, history: DataFrame, parameters: dict[str, Any] | None = None
    ) -> float:
        """Score `parameters` (default: the current ones) on the last bars of
        `history`, holding from each entry signal to the next exit signal."""
        entries, exits = self._base_signals(
            history, parameters or self.base_strategy.parameters
        )
        held = pd.Series(np.nan, index=history.index)
        held[exits] = 0.0
        held[entries] = 1.0
        returns = held.ffill().fillna(0.0).shift(1) * history["close"].pct_change()
        return self.calculate_performance_metric(
            returns.dropna().iloc[-self.lookback_period :]
        )

    def adapt_parameters(self, history: DataFrame) -> None:
        """Adapt the parameters to `history`, the prices known so far."""
        before = self.base_strategy.parameters.copy()
        performance = self.trailing_performance(history)

        if self.adaptation_method == "gradient":
            gradients = {}
            for name, info in self.get_adaptable_parameters().items():
                if name in before:
                    whole = isinstance(self.original_parameters[name], int)
                    probe = 1 if whole else info["step"]
                    higher, lower = (
                        self.trailing_performance(
                            history, {**before, name: before[name] + change}
                        )
                        for change in (probe, -probe)
                    )
                    gradients[name] = (higher - lower) / 2
            self.adapt_parameters_gradient(gradients)
        else:
            self.adapt_parameters_random_search()
            if self.trailing_performance(history) <= performance:
                self.base_strategy.parameters = before

        self.performance_history.append(performance)
        self.parameter_history.append(self.base_strategy.parameters.copy())

    def generate_signals(self, data: DataFrame) -> tuple[Series, Series]:
        """Generate adaptive trading signals (see the module docstring).

        Args:
            data: Price data with OHLCV columns

        Returns:
            Tuple of (entry_signals, exit_signals) as boolean Series
        """
        # Parameters left from an earlier run may know later prices than `data`.
        self.reset_to_original()
        entry_signals = pd.Series(False, index=data.index)
        exit_signals = pd.Series(False, index=data.index)

        for start in range(0, len(data), self.adaptation_frequency):
            if start >= self.lookback_period:
                self.adapt_parameters(data.iloc[:start])
            block = slice(start, start + self.adaptation_frequency)
            entries, exits = self._base_signals(
                data.iloc[: block.stop], self.base_strategy.parameters
            )
            entry_signals.iloc[block] = entries.iloc[block]
            exit_signals.iloc[block] = exits.iloc[block]

        return entry_signals, exit_signals

    def get_adaptation_history(self) -> dict[str, Any]:
        """Get history of parameter adaptations.

        Returns:
            Dictionary with adaptation history
        """
        return {
            "performance_history": self.performance_history,
            "parameter_history": self.parameter_history,
            "current_parameters": self.base_strategy.parameters,
            "original_parameters": self.original_parameters,
        }

    def reset_to_original(self) -> None:
        """Reset strategy parameters to original values."""
        self.base_strategy.parameters = self.original_parameters.copy()
        self.performance_history = []
        self.parameter_history = []
