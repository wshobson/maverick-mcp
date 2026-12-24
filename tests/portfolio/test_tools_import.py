"""Tests for maverick.portfolio.tools_import, called through an MCP client."""

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastmcp import Client, FastMCP

from maverick.platform.config import DatabaseSettings
from maverick.platform.db import create_engine_from_settings
from maverick.portfolio import tools, tools_import
from maverick.portfolio.service import PortfolioService
from tests.portfolio import csv_samples

NAME = "portfolio_import_positions"


@pytest.fixture
async def client(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "_service", None)
    monkeypatch.setattr(tools_import, "_service", None)
    market_data = AsyncMock()
    market_data.get_fundamentals.side_effect = RuntimeError("no network in tests")
    market_data.get_quote.side_effect = RuntimeError("no network in tests")
    engine = create_engine_from_settings(
        DatabaseSettings(url=f"sqlite:///{tmp_path}/tools.db")
    )
    tools.configure(PortfolioService(engine, market_data))
    mcp = FastMCP("test")
    tools.register(mcp)
    async with Client(mcp) as connected:
        yield connected
    engine.dispose()


async def _call(client: Client, tool: str, **arguments) -> dict:
    result = await client.call_tool(tool, arguments)
    assert result.structured_content is not None
    return result.structured_content


async def test_preview_then_confirm_then_repeat(client):
    preview = await _call(client, NAME, csv_text=csv_samples.PLAIN)
    empty = await _call(client, "portfolio_get_my_portfolio")
    saved = await _call(client, NAME, csv_text=csv_samples.PLAIN, confirm=True)
    repeat = await _call(client, NAME, csv_text=csv_samples.PLAIN, confirm=True)
    held = await _call(client, "portfolio_get_my_portfolio")

    assert (preview["status"], preview["saved"]) == ("success", False)
    assert empty["positions"] == []
    assert saved["saved"] is True
    assert saved["positions"] == preview["positions"]
    # Money is text in the result, so no digit is lost on the way out.
    assert saved["positions"][1] == {
        "ticker": "MSFT",
        "shares": "2.50000000",
        "average_cost_basis": "250.2500",
        "total_cost": "625.6250",
        "rows": [3],
    }
    assert (repeat["saved"], repeat["already_held"]) == (False, ["AAPL", "MSFT"])
    assert [p["ticker"] for p in held["positions"]] == ["AAPL", "MSFT"]


async def test_the_result_names_columns_and_skipped_rows(client):
    result = await _call(client, NAME, csv_text=csv_samples.SCHWAB)

    assert result["columns"] == [
        {
            "header_row": 4,
            "symbol": "Symbol",
            "shares": "Qty (Quantity)",
            "cost_per_share": None,
            "total_cost": "Cost Basis",
        }
    ]
    assert {"row", "end_row", "symbol", "reason"} == set(result["skipped"][0])
    assert result["purchase_date"]


async def test_a_file_path_is_not_opened(client, tmp_path: Path):
    path = tmp_path / "positions.csv"
    path.write_text(csv_samples.PLAIN)

    result = await _call(client, NAME, csv_text=str(path), confirm=True)

    assert result["status"] == "error"
    assert "not its path" in result["error"]


async def test_errors_are_returned_not_raised(client):
    result = await _call(client, NAME, csv_text=csv_samples.VANGUARD_HOLDINGS)

    assert result["status"] == "error"
    assert "no cost column" in result["error"]


async def test_the_tool_is_described_for_the_model(client):
    [tool] = [tool for tool in await client.list_tools() if tool.name == NAME]

    assert tool.annotations.read_only_hint is False
    assert tool.annotations.destructive_hint is False
    assert tool.annotations.idempotent_hint is True
    for phrase in ("portfolio_add_position", "confirm=True", "already held"):
        assert phrase in tool.description
    properties = tool.input_schema["properties"]
    assert set(properties) == {"csv_text", "confirm", "user_id", "portfolio_name"}
    assert tool.input_schema["required"] == ["csv_text"]
    assert all(properties[name].get("description") for name in properties)


async def test_unconfigured_service_is_an_error(monkeypatch):
    monkeypatch.setattr(tools_import, "_service", None)

    result = await tools_import.portfolio_import_positions(csv_samples.PLAIN)

    assert result["status"] == "error"
    assert "configure" in result["error"]
