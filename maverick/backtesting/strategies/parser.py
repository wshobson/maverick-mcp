"""Natural-language strategy parser. Third-layer sibling: imports `templates`
(same package) and, lazily, `maverick.platform.llm`.

Ports `StrategyParser` from `maverick_mcp/backtesting/strategies/parser.py`.
`parse_simple` -- pure keyword/regex matching against `STRATEGY_TEMPLATES`,
zero dependencies -- keeps the legacy structure and its private
`_parse_*_strategy` helpers, but matches keywords as whole words, reads the RSI
period, and accepts any number for momentum. It is the only method the legacy `parse_strategy`
MCP tool ever called: `parse_with_llm` existed in the class but its `llm`
constructor argument was never wired to any configuration anywhere in the
legacy call graph (confirmed by `git log --all -p` over the legacy file and
its one live caller, `api/routers/backtesting.py` at commit `45cb626`), so
`self.llm` was always `None` and `parse_with_llm` always fell straight
through to `parse_simple`.

`parse_with_llm` is rewired off that hardcoded (and always-`None`)
`langchain_anthropic.ChatAnthropic` slot onto the BYOK seam
(`maverick.platform.llm.get_llm()`). Both `get_llm` and the langchain prompt
helper (`langchain_core.prompts.PromptTemplate`) are imported lazily, inside
the method body, so this module -- part of the `[backtesting]` extra -- keeps
importing cleanly on a base install with neither vectorbt nor the
`[research]` extra's langchain packages present.

Degradation is parity, not a regression: when no LLM is configured
(`get_llm()` raises `ValueError`) or its provider package isn't installed
(`ImportError`), `parse_with_llm` degrades to `parse_simple` and marks the
result `"method": "simple_degraded"` -- exactly the legacy tool's only
ever-exercised behavior. The same degrade-and-mark happens if the model
responds with something that isn't valid JSON (legacy behavior, preserved).
A successful LLM parse is marked `"method": "llm"`.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .templates import STRATEGY_TEMPLATES

# An RSI period named as such: "21 period", "period of 21", "21-day RSI",
# "RSI 21 day", "RSI(21)".
_RSI_PERIOD = re.compile(
    r"(\d+)[\s-]*(?:day[\s-]+|bar[\s-]+)?period"
    r"|period(?:\s+of)?\s+(\d+)"
    r"|(\d+)[\s-]*(?:day|bar)s?\s+rsi"
    r"|rsi[\s-]*(\d+)[\s-]*(?:day|bar)"
    r"|rsi\s*\(\s*(\d+)"
)
# A bare number after the name, as in "RSI 21", can be a period or a level.
_RSI_BARE_NUMBER = re.compile(r"rsi[\s-]*(\d+)")


def _has_word(text: str, *words: str) -> bool:
    """Whether `text` holds one of `words`, or its plural, as a whole word.

    Only letters extend a word, so "SMA50" and "sma_cross" hold "sma", and
    "smart" and "reversion" do not hold "sma" and "rsi".
    """
    return any(re.search(rf"(?<![a-z]){word}s?(?![a-z])", text) for word in words)


class StrategyParser:
    """Parser for converting natural language into a strategy type + parameters."""

    def __init__(self) -> None:
        self.templates = STRATEGY_TEMPLATES

    def parse_simple(self, description: str) -> dict[str, Any]:
        """Parse simple strategy descriptions without LLM.

        Args:
            description: Natural language strategy description

        Returns:
            Strategy configuration
        """
        description_lower = description.lower()

        # Try to match known strategy patterns
        if (
            _has_word(description_lower, "sma")
            or "moving average cross" in description_lower
            and not _has_word(description_lower, "ema", "exponential")
        ):
            return self._parse_sma_strategy(description)
        elif _has_word(description_lower, "rsi"):
            return self._parse_rsi_strategy(description)
        elif _has_word(description_lower, "macd"):
            return self._parse_macd_strategy(description)
        elif _has_word(description_lower, "bollinger", "band"):
            return self._parse_bollinger_strategy(description)
        elif _has_word(description_lower, "momentum"):
            return self._parse_momentum_strategy(description)
        elif _has_word(description_lower, "ema", "exponential"):
            return self._parse_ema_strategy(description)
        elif _has_word(description_lower, "breakout", "channel"):
            return self._parse_breakout_strategy(description)
        elif _has_word(description_lower, "reversion"):
            return self._parse_mean_reversion_strategy(description)
        else:
            # Default to momentum if no clear match
            return {
                "strategy_type": "momentum",
                "parameters": self.templates["momentum"]["parameters"],
            }

    def _parse_sma_strategy(self, description: str) -> dict[str, Any]:
        """Parse SMA crossover strategy from description."""
        # Extract numbers from description
        numbers = re.findall(r"\d+", description)

        params = dict(self.templates["sma_cross"]["parameters"])
        if len(numbers) >= 2:
            params["fast_period"] = int(numbers[0])
            params["slow_period"] = int(numbers[1])
        elif len(numbers) == 1:
            params["fast_period"] = int(numbers[0])

        return {
            "strategy_type": "sma_cross",
            "parameters": params,
        }

    def _parse_rsi_strategy(self, description: str) -> dict[str, Any]:
        """Parse RSI strategy from description."""
        text = description.lower()
        params = dict(self.templates["rsi"]["parameters"])

        match = _RSI_PERIOD.search(text)
        if match is None:
            match = _RSI_BARE_NUMBER.search(text)
            if match is not None:
                number = int(match.group(1))
                rest = [int(n) for n in re.findall(r"\d+", text[match.end() :])]
                # "RSI 20/80" and "RSI 30" give levels, not a period.
                paired = bool(rest) and min(rest) > 35
                if not (number < 15 or (number < 25 and not paired)):
                    match = None
        if match is not None:
            period = int(next(group for group in match.groups() if group))
            if period >= 2:
                params["period"] = period
                text = text[: match.start()] + text[match.end() :]

        for number in map(int, re.findall(r"\d+", text)):
            # Oversold is typically 20-35
            if 15 <= number <= 35:
                params["oversold"] = number
            # Overbought is typically 65-85
            elif 65 <= number <= 85:
                params["overbought"] = number

        return {
            "strategy_type": "rsi",
            "parameters": params,
        }

    def _parse_macd_strategy(self, description: str) -> dict[str, Any]:
        """Parse MACD strategy from description."""
        numbers = re.findall(r"\d+", description)

        params = dict(self.templates["macd"]["parameters"])
        if len(numbers) >= 3:
            params["fast_period"] = int(numbers[0])
            params["slow_period"] = int(numbers[1])
            params["signal_period"] = int(numbers[2])

        return {
            "strategy_type": "macd",
            "parameters": params,
        }

    def _parse_bollinger_strategy(self, description: str) -> dict[str, Any]:
        """Parse Bollinger Bands strategy from description."""
        numbers = re.findall(r"\d+\.?\d*", description)

        params = dict(self.templates["bollinger"]["parameters"])
        for num in numbers:
            num_val = float(num)
            # Period is typically 10-30
            if num_val == int(num_val) and 5 <= num_val <= 50:
                params["period"] = int(num_val)
            # Std dev is typically 1.5-3.0
            elif 1.0 <= num_val <= 4.0:
                params["std_dev"] = num_val

        return {
            "strategy_type": "bollinger",
            "parameters": params,
        }

    def _parse_momentum_strategy(self, description: str) -> dict[str, Any]:
        """Parse momentum strategy from description."""
        params = dict(self.templates["momentum"]["parameters"])
        for num, percent in re.findall(r"(\d+\.?\d*)\s*(%?)", description):
            num_val = float(num)
            # Percentage notation is a threshold (e.g., "5%" -> 0.05)
            if percent:
                params["threshold"] = num_val / 100
            # Lookback is typically 10-50, and at most a year of trading days
            elif num_val == int(num_val) and 5 <= num_val <= 252:
                params["lookback"] = int(num_val)
            # Threshold is typically 0.01-0.20
            elif 0.001 <= num_val <= 0.5:
                params["threshold"] = num_val

        return {
            "strategy_type": "momentum",
            "parameters": params,
        }

    def _parse_ema_strategy(self, description: str) -> dict[str, Any]:
        """Parse EMA crossover strategy from description."""
        numbers = re.findall(r"\d+", description)

        params = dict(self.templates["ema_cross"]["parameters"])
        if len(numbers) >= 2:
            params["fast_period"] = int(numbers[0])
            params["slow_period"] = int(numbers[1])
        elif len(numbers) == 1:
            params["fast_period"] = int(numbers[0])

        return {
            "strategy_type": "ema_cross",
            "parameters": params,
        }

    def _parse_breakout_strategy(self, description: str) -> dict[str, Any]:
        """Parse breakout strategy from description."""
        numbers = re.findall(r"\d+", description)

        params = dict(self.templates["breakout"]["parameters"])
        if len(numbers) >= 2:
            params["lookback"] = int(numbers[0])
            params["exit_lookback"] = int(numbers[1])
        elif len(numbers) == 1:
            params["lookback"] = int(numbers[0])

        return {
            "strategy_type": "breakout",
            "parameters": params,
        }

    def _parse_mean_reversion_strategy(self, description: str) -> dict[str, Any]:
        """Parse mean reversion strategy from description."""
        numbers = re.findall(r"\d+\.?\d*", description)

        params = dict(self.templates["mean_reversion"]["parameters"])
        for num in numbers:
            num_val = float(num)
            if num_val == int(num_val) and 5 <= num_val <= 100:
                params["ma_period"] = int(num_val)
            elif 0.001 <= num_val <= 0.2:
                if "entry" in description.lower():
                    params["entry_threshold"] = num_val
                elif "exit" in description.lower():
                    params["exit_threshold"] = num_val

        return {
            "strategy_type": "mean_reversion",
            "parameters": params,
        }

    async def parse_with_llm(self, description: str) -> dict[str, Any]:
        """Parse complex strategy descriptions using the configured BYOK LLM,
        degrading to `parse_simple` when no LLM is configured or its provider
        package isn't installed (see module docstring).

        Args:
            description: Natural language strategy description

        Returns:
            Strategy configuration with an added `"method"` key: `"llm"` for a
            successful model-backed parse, `"simple_degraded"` when it fell
            back to `parse_simple` for any reason (no LLM configured, the
            provider package missing, or a non-JSON model response).
        """
        try:
            from maverick.platform.llm import get_llm

            llm = get_llm()
        except (ValueError, ImportError):
            result = self.parse_simple(description)
            result["method"] = "simple_degraded"
            return result

        from langchain_core.prompts import PromptTemplate

        prompt = PromptTemplate(
            input_variables=["description", "available_strategies"],
            template="""
            Convert this trading strategy description into a structured format.

            Description: {description}

            Available strategy types:
            {available_strategies}

            Return a JSON object with:
            - strategy_type: one of the available types
            - parameters: dictionary of parameters for that strategy
            - entry_logic: description of entry conditions
            - exit_logic: description of exit conditions

            Example response:
            {{
                "strategy_type": "sma_cross",
                "parameters": {{
                    "fast_period": 10,
                    "slow_period": 20
                }},
                "entry_logic": "Buy when fast SMA crosses above slow SMA",
                "exit_logic": "Sell when fast SMA crosses below slow SMA"
            }}
            """,
        )

        available = "\n".join(
            [f"- {k}: {v['description']}" for k, v in self.templates.items()]
        )

        response = await llm.ainvoke(
            prompt.format(description=description, available_strategies=available)
        )

        # `BaseMessage.content` is typed `str | list[str | dict[str, Any]]` (the list
        # form covers multimodal content blocks); a plain chat completion is always
        # `str` in practice, but narrow explicitly so both the type checker and a
        # stray non-str response degrade cleanly instead of raising.
        content = response.content
        text = content if isinstance(content, str) else json.dumps(content)

        try:
            result = json.loads(text)
        except json.JSONDecodeError:
            result = self.parse_simple(description)
            result["method"] = "simple_degraded"
            return result

        if not isinstance(result, dict):
            # Valid JSON but not an object (e.g. a bare array or string) -- degrade the
            # same way as the JSONDecodeError path instead of raising `TypeError` on
            # `result["method"] = "llm"` below.
            result = self.parse_simple(description)
            result["method"] = "simple_degraded"
            return result

        result["method"] = "llm"
        return result

    def validate_strategy(self, config: dict[str, Any]) -> bool:
        """Validate strategy configuration.

        Args:
            config: Strategy configuration

        Returns:
            True if valid
        """
        strategy_type = config.get("strategy_type")
        if strategy_type not in self.templates:
            return False

        template = self.templates[strategy_type]
        required_params = set(template["parameters"].keys())
        provided_params = set(config.get("parameters", {}).keys())

        # Check if all required parameters are present
        return required_params.issubset(provided_params)

    def explain_invalid(self, config: dict[str, Any]) -> str:
        """Say why `validate_strategy` refused `config`."""
        strategy_type = config.get("strategy_type")
        if strategy_type not in self.templates:
            return f"unknown strategy type {strategy_type!r}"
        required = self.templates[strategy_type]["parameters"]
        missing = [
            name for name in required if name not in config.get("parameters", {})
        ]
        return f"missing parameters: {', '.join(missing)}"
