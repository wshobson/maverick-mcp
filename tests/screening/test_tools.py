"""Tests for maverick.screening.tools."""

from functools import partial
from typing import Any, get_args

import pytest
from fastmcp import Client, FastMCP

from maverick.screening import tools
from maverick.screening.config import ScreeningSettings
from maverick.screening.types import (
    LastRun,
    ScreeningCriteria,
    ScreeningResult,
    ScreenName,
    ScreenRun,
    ScreenUniverse,
    UniverseName,
)


def _result(
    symbol: str, screen: ScreenName = "bullish", combined_score: int = 90
) -> ScreeningResult:
    return ScreeningResult(
        symbol=symbol,
        screen=screen,
        date_analyzed="2026-07-19",
        close=190.5,
        combined_score=combined_score,
        momentum_score=None,
        indicators={"rsi14": 65.0},
        flags={"close_above_sma50": True},
        reason="stub reason",
    )


def _universe(
    requested: UniverseName = "combined",
    used: UniverseName = "combined",
    local: int = 1,
    large_cap: int = 3,
    note: str | None = None,
) -> ScreenUniverse:
    return ScreenUniverse(
        requested=requested,
        used=used,
        symbols_local=local,
        symbols_large_cap=large_cap,
        note=note,
    )


def _run(
    screen: ScreenName,
    screened: int = 4,
    qualified: int = 1,
    failed: int = 0,
    universe: ScreenUniverse | None = None,
) -> ScreenRun:
    return ScreenRun(
        screen=screen,
        symbols_screened=screened,
        symbols_qualified=qualified,
        symbols_failed=failed,
        date_analyzed="2026-07-19",
        duration_seconds=0.42,
        universe=universe or _universe(),
    )


class StubService:
    """Async fakes matching `ScreeningService`'s public surface."""

    def __init__(self) -> None:
        self.settings = ScreeningSettings()
        self.bullish_calls: list[tuple[int | None, int | None]] = []
        self.bearish_calls: list[tuple[int | None, int | None]] = []
        self.supply_demand_calls: list[tuple[int | None, float | None]] = []
        self.all_calls = 0
        self.criteria_calls: list[tuple[ScreeningCriteria, int | None, str]] = []
        self.run_screen_calls: list[str] = []
        self.run_all_calls = 0
        self.universes: list[str] = []
        self.last_run_calls: list[str] = []
        # The newest run of each screen; every screen has stored results.
        stored = LastRun(date_analyzed="2026-07-19", symbols_qualified=1)
        self.last_runs: dict[str, LastRun | None] = {
            "bullish": stored,
            "bearish": stored,
            "supply_demand": stored,
        }

        self.bullish_result = [_result("AAPL", "bullish", 90)]
        self.bearish_result = [_result("XOM", "bearish", 80)]
        self.supply_demand_result = [_result("MSFT", "supply_demand", 75)]
        self.criteria_result = [_result("GOOG", "bullish", 95)]
        self.run_screen_result = _run("bullish")
        self.run_all_result = {
            "bullish": _run("bullish"),
            "bearish": _run("bearish"),
            "supply_demand": _run("supply_demand"),
        }

        self.raise_on_bullish: Exception | None = None
        self.raise_on_criteria: Exception | None = None
        self.raise_on_run_screen: Exception | None = None

    async def get_bullish(
        self, limit: int | None = None, min_score: int | None = None
    ) -> list[ScreeningResult]:
        self.bullish_calls.append((limit, min_score))
        if self.raise_on_bullish is not None:
            raise self.raise_on_bullish
        return self.bullish_result

    async def get_bearish(
        self, limit: int | None = None, min_score: int | None = None
    ) -> list[ScreeningResult]:
        self.bearish_calls.append((limit, min_score))
        return self.bearish_result

    async def get_supply_demand(
        self, limit: int | None = None, min_momentum_score: float | None = None
    ) -> list[ScreeningResult]:
        self.supply_demand_calls.append((limit, min_momentum_score))
        return self.supply_demand_result

    async def get_all(self):
        self.all_calls += 1
        from maverick.screening.types import AllScreeningResults

        return AllScreeningResults(
            bullish=self.bullish_result,
            bearish=self.bearish_result,
            supply_demand=self.supply_demand_result,
        )

    async def get_by_criteria(
        self,
        criteria: ScreeningCriteria,
        limit: int | None = None,
        screen: str = "bullish",
    ) -> list[ScreeningResult]:
        self.criteria_calls.append((criteria, limit, screen))
        if self.raise_on_criteria is not None:
            raise self.raise_on_criteria
        return self.criteria_result

    async def run_screen(self, screen: str, universe: str = "combined") -> ScreenRun:
        self.run_screen_calls.append(screen)
        self.universes.append(universe)
        if self.raise_on_run_screen is not None:
            raise self.raise_on_run_screen
        return self.run_screen_result

    async def run_all_screens(self, universe: str = "combined") -> dict[str, ScreenRun]:
        self.run_all_calls += 1
        self.universes.append(universe)
        return self.run_all_result

    async def get_last_run(self, screen: str) -> LastRun | None:
        self.last_run_calls.append(screen)
        return self.last_runs[screen]


@pytest.fixture
def stub_service() -> Any:
    stub = StubService()
    tools.configure(stub)  # ty: ignore[invalid-argument-type]  # duck-typed stub
    yield stub


# ---------------------------------------------------------------------------
# unconfigured service: _require_service() raises before any service call
# ---------------------------------------------------------------------------


async def test_unconfigured_service_returns_configure_error_payload():
    tools.configure(None)  # ty: ignore[invalid-argument-type]  # reset to unconfigured

    result = await tools.screening_get_bullish()

    assert result == {
        "status": "error",
        "error": "screening.tools: configure(service) was not called",
    }


# ---------------------------------------------------------------------------
# screening_get_bullish
# ---------------------------------------------------------------------------


async def test_get_bullish_returns_model_dump_list_plus_status_and_count(stub_service):
    result = await tools.screening_get_bullish(limit=10, min_score=50)

    assert result["status"] == "success"
    assert result["count"] == 1
    assert result["results"][0]["symbol"] == "AAPL"
    assert stub_service.bullish_calls == [(10, 50)]


async def test_get_bullish_defaults(stub_service):
    await tools.screening_get_bullish()

    assert stub_service.bullish_calls == [(20, None)]


async def test_get_bullish_service_exception_returns_error_payload(stub_service):
    stub_service.raise_on_bullish = RuntimeError("boom")

    result = await tools.screening_get_bullish()

    assert result == {"status": "error", "error": "boom"}


async def test_get_bullish_with_results_has_no_message(stub_service):
    result = await tools.screening_get_bullish()

    assert "message" not in result
    assert stub_service.last_run_calls == []


# ---------------------------------------------------------------------------
# empty results: never run, nothing qualified, or only the filter left nothing
# ---------------------------------------------------------------------------

_EMPTY_READS = [
    ("bullish", "bullish_result", tools.screening_get_bullish),
    ("bearish", "bearish_result", tools.screening_get_bearish),
    ("supply_demand", "supply_demand_result", tools.screening_get_supply_demand),
    ("bullish", "criteria_result", tools.screening_get_by_criteria),
    (
        "bearish",
        "criteria_result",
        partial(tools.screening_get_by_criteria, screen="bearish"),
    ),
]
_NOTHING_QUALIFIED = LastRun(date_analyzed="2026-12-23", symbols_qualified=0)


@pytest.mark.parametrize(("screen", "result_name", "tool"), _EMPTY_READS)
async def test_empty_result_before_any_run_says_to_run_the_screens(
    stub_service, screen, result_name, tool
):
    setattr(stub_service, result_name, [])
    stub_service.last_runs[screen] = None

    assert await tool() == {
        "status": "success",
        "results": [],
        "count": 0,
        "message": (
            f"No run of the {screen} screen is recorded. Call "
            "screening_run_screens to calculate results."
        ),
    }


@pytest.mark.parametrize(("screen", "result_name", "tool"), _EMPTY_READS)
async def test_empty_result_after_a_run_with_no_match_gives_the_date(
    stub_service, screen, result_name, tool
):
    setattr(stub_service, result_name, [])
    stub_service.last_runs[screen] = _NOTHING_QUALIFIED

    result = await tool()

    assert result["results"] == []
    assert result["message"] == (
        f"The {screen} screen ran on 2026-12-23 and no symbol qualified."
    )


@pytest.mark.parametrize(("screen", "result_name", "tool"), _EMPTY_READS)
async def test_a_filter_that_leaves_nothing_is_a_plain_empty_list(
    stub_service, screen, result_name, tool
):
    setattr(stub_service, result_name, [])

    assert await tool() == {"status": "success", "results": [], "count": 0}


async def test_get_all_explains_each_empty_list(stub_service):
    stub_service.bearish_result = []
    stub_service.supply_demand_result = []
    stub_service.last_runs["bearish"] = _NOTHING_QUALIFIED
    stub_service.last_runs["supply_demand"] = None

    result = await tools.screening_get_all()

    assert result["status"] == "success"
    assert len(result["bullish"]) == 1
    assert result["message"] == (
        "The bearish screen ran on 2026-12-23 and no symbol qualified. "
        "No run of the supply_demand screen is recorded. Call "
        "screening_run_screens to calculate results."
    )
    assert stub_service.last_run_calls == ["bearish", "supply_demand"]


async def test_get_all_with_results_in_every_list_has_no_message(stub_service):
    assert "message" not in await tools.screening_get_all()
    assert stub_service.last_run_calls == []


# ---------------------------------------------------------------------------
# screening_get_bearish
# ---------------------------------------------------------------------------


async def test_get_bearish_returns_model_dump_list_plus_status_and_count(stub_service):
    result = await tools.screening_get_bearish(limit=5, min_score=40)

    assert result["status"] == "success"
    assert result["count"] == 1
    assert result["results"][0]["symbol"] == "XOM"
    assert stub_service.bearish_calls == [(5, 40)]


# ---------------------------------------------------------------------------
# screening_get_supply_demand
# ---------------------------------------------------------------------------


async def test_get_supply_demand_returns_model_dump_list_plus_status_and_count(
    stub_service,
):
    result = await tools.screening_get_supply_demand(limit=15, min_momentum_score=70.0)

    assert result["status"] == "success"
    assert result["count"] == 1
    assert result["results"][0]["symbol"] == "MSFT"
    assert stub_service.supply_demand_calls == [(15, 70.0)]


# ---------------------------------------------------------------------------
# screening_get_all
# ---------------------------------------------------------------------------


async def test_get_all_returns_all_screening_results_dump_plus_status(stub_service):
    result = await tools.screening_get_all()

    assert result["status"] == "success"
    assert result["bullish"][0]["symbol"] == "AAPL"
    assert result["bearish"][0]["symbol"] == "XOM"
    assert result["supply_demand"][0]["symbol"] == "MSFT"
    assert stub_service.all_calls == 1


# ---------------------------------------------------------------------------
# screening_get_by_criteria
# ---------------------------------------------------------------------------


async def test_get_by_criteria_builds_criteria_and_returns_payload(stub_service):
    result = await tools.screening_get_by_criteria(
        min_momentum_score=60.0,
        min_volume=1_000_000,
        max_price=200.0,
        min_combined_score=70,
        limit=25,
    )

    assert result["status"] == "success"
    assert result["count"] == 1
    assert result["results"][0]["symbol"] == "GOOG"
    assert len(stub_service.criteria_calls) == 1
    criteria, limit, _screen = stub_service.criteria_calls[0]
    assert criteria == ScreeningCriteria(
        min_momentum_score=60.0,
        min_volume=1_000_000,
        max_price=200.0,
        min_combined_score=70,
    )
    assert limit == 25


async def test_get_by_criteria_defaults(stub_service):
    await tools.screening_get_by_criteria()

    assert stub_service.criteria_calls == [(ScreeningCriteria(), 20, "bullish")]


@pytest.mark.parametrize("screen", get_args(ScreenName))
async def test_get_by_criteria_filters_the_chosen_screen(stub_service, screen):
    await tools.screening_get_by_criteria(screen=screen, max_price=50.0)

    assert stub_service.criteria_calls == [
        (ScreeningCriteria(max_price=50.0), 20, screen)
    ]


async def test_get_by_criteria_lists_the_screens_and_returns_the_error_payload(
    stub_service,
):
    stub_service.raise_on_criteria = ValueError("Unknown screen: 'bogus'")
    mcp = FastMCP("test")
    tools.register(mcp)

    async with Client(mcp) as client:
        [tool] = [
            t
            for t in await client.list_tools()
            if t.name == "screening_get_by_criteria"
        ]
        result = await client.call_tool(tool.name, {"screen": "bogus"})

    screen = tool.input_schema["properties"]["screen"]
    assert screen["enum"] == list(get_args(ScreenName))
    assert screen["default"] == "bullish"
    assert result.data == {"status": "error", "error": "Unknown screen: 'bogus'"}


# ---------------------------------------------------------------------------
# screening_run_screens
# ---------------------------------------------------------------------------


async def test_run_screens_with_no_screen_runs_all(stub_service):
    result = await tools.screening_run_screens()

    assert result["status"] == "success"
    assert result["count"] == 3
    assert set(result["results"]) == {"bullish", "bearish", "supply_demand"}
    assert result["results"]["bullish"]["symbols_screened"] == 4
    assert stub_service.run_all_calls == 1
    assert stub_service.run_screen_calls == []


async def test_run_screens_with_explicit_screen_runs_only_that_one(stub_service):
    result = await tools.screening_run_screens(screen="bullish")

    assert result["status"] == "success"
    assert result["count"] == 1
    assert set(result["results"]) == {"bullish"}
    assert stub_service.run_screen_calls == ["bullish"]
    assert stub_service.run_all_calls == 0


async def test_run_screens_defaults_to_the_combined_universe(stub_service):
    await tools.screening_run_screens()
    await tools.screening_run_screens(screen="bullish")

    assert stub_service.universes == ["combined", "combined"]


async def test_run_screens_passes_the_universe_to_the_service(stub_service):
    await tools.screening_run_screens(universe="local")
    await tools.screening_run_screens(screen="bearish", universe="local")

    assert stub_service.universes == ["local", "local"]


async def test_run_screens_reports_the_universe_once_at_the_top(stub_service):
    result = await tools.screening_run_screens()

    assert result["universe"] == {
        "requested": "combined",
        "used": "combined",
        "symbols_local": 1,
        "symbols_large_cap": 3,
        "note": None,
    }
    for run in result["results"].values():
        assert "universe" not in run


async def test_run_screens_reports_a_fallback_to_local_symbols(stub_service):
    note = "Yahoo's stock screener was unavailable."
    stub_service.run_screen_result = _run(
        "bullish", universe=_universe(used="local", large_cap=0, note=note)
    )

    result = await tools.screening_run_screens(screen="bullish")

    assert result["status"] == "success"
    assert result["universe"]["used"] == "local"
    assert result["universe"]["note"] == note


async def test_run_screens_schema_lists_the_allowed_values(stub_service):
    mcp = FastMCP("test")
    tools.register(mcp)

    async with Client(mcp) as client:
        [tool] = [
            t for t in await client.list_tools() if t.name == "screening_run_screens"
        ]

    screen, universe = (
        tool.input_schema["properties"][name] for name in ("screen", "universe")
    )
    assert screen["anyOf"][0]["enum"] == list(get_args(ScreenName))
    assert screen["default"] is None
    assert universe["enum"] == list(get_args(UniverseName))
    assert universe["default"] == "combined"


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"screen": "bogus"}, "Unknown screen: 'bogus'"),
        ({"screen": "bullish", "universe": "sp500"}, "Unknown universe: 'sp500'"),
    ],
)
async def test_run_screens_returns_the_error_payload_for_other_values(
    stub_service, arguments, error
):
    """The schema lists the values, but the service is what checks them."""
    stub_service.raise_on_run_screen = ValueError(error)
    mcp = FastMCP("test")
    tools.register(mcp)

    async with Client(mcp) as client:
        result = await client.call_tool("screening_run_screens", arguments)

    assert result.data == {"status": "error", "error": error}


def _assert_explains_how_to_add_symbols(result: dict[str, Any]) -> None:
    assert result["status"] == "error"
    message = result["error"]
    assert "market_data_get_price_history" in message
    assert "market_data_get_price_history_batch" in message


async def test_run_screens_local_with_no_symbols_explains_how_to_get_some(
    stub_service,
):
    empty = _universe(requested="local", used="local", local=0, large_cap=0)
    stub_service.run_all_result = {
        name: _run(name, screened=0, qualified=0, universe=empty)
        for name in ("bullish", "bearish", "supply_demand")
    }

    result = await tools.screening_run_screens(universe="local")

    _assert_explains_how_to_add_symbols(result)
    assert "No symbols are loaded locally yet" in result["error"]
    assert 'universe="combined"' in result["error"]


async def test_run_screens_combined_with_no_symbols_at_all_blames_yahoo(
    stub_service,
):
    empty = _universe(used="local", local=0, large_cap=0, note="unused here")
    stub_service.run_screen_result = _run(
        "bullish", screened=0, qualified=0, universe=empty
    )

    result = await tools.screening_run_screens(screen="bullish")

    _assert_explains_how_to_add_symbols(result)
    assert "Yahoo" in result["error"]
    assert "Try again later" in result["error"]


async def test_run_screens_with_no_qualifiers_is_still_success(stub_service):
    stub_service.run_screen_result = _run("bullish", screened=4, qualified=0)

    result = await tools.screening_run_screens(screen="bullish")

    assert result["status"] == "success"
    assert result["results"]["bullish"]["symbols_qualified"] == 0


async def test_run_screens_service_exception_returns_error_payload(stub_service):
    stub_service.raise_on_run_screen = ValueError("Unknown screen: 'bogus'")

    result = await tools.screening_run_screens(screen="bogus")

    assert result == {"status": "error", "error": "Unknown screen: 'bogus'"}


# ---------------------------------------------------------------------------
# register: attaches six tools with honest annotations
# ---------------------------------------------------------------------------


_EXPECTED_TOOL_NAMES = {
    "screening_get_bullish",
    "screening_get_bearish",
    "screening_get_supply_demand",
    "screening_get_all",
    "screening_get_by_criteria",
    "screening_run_screens",
}


async def test_register_attaches_six_tools_with_screening_names(stub_service):
    mcp = FastMCP("test")
    tools.register(mcp)

    registered = await mcp.list_tools()

    assert {tool.name for tool in registered} == _EXPECTED_TOOL_NAMES


async def test_register_marks_all_but_run_screens_read_only(stub_service):
    mcp = FastMCP("test")
    tools.register(mcp)

    for name in _EXPECTED_TOOL_NAMES - {"screening_run_screens"}:
        tool = await mcp.get_tool(name)
        assert tool is not None
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True


async def test_register_marks_run_screens_honestly_non_read_only(stub_service):
    mcp = FastMCP("test")
    tools.register(mcp)

    tool = await mcp.get_tool("screening_run_screens")

    assert tool is not None
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is False
    assert tool.annotations.destructive_hint is False
    assert tool.annotations.idempotent_hint is True


async def test_register_in_memory_client_round_trips_get_bullish(stub_service):
    mcp = FastMCP("test")
    tools.register(mcp)

    async with Client(mcp) as client:
        result = await client.call_tool("screening_get_bullish", {"limit": 10})

    assert result.data["status"] == "success"
    assert result.data["results"][0]["symbol"] == "AAPL"
    assert stub_service.bullish_calls == [(10, None)]
