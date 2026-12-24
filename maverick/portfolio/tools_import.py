"""CSV import MCP tool, split out of `tools.py` to stay under the package's
500-line-per-file cap (`tests/structure/test_harness_rules.py`). Same layer
as `tools.py`, which registers it and forwards the service to `configure`
here (`tools_journal.py` is wired the same way).
"""

from typing import Any

from maverick.portfolio.service import PortfolioService

_service: PortfolioService | None = None


def configure(service: PortfolioService | None) -> None:
    global _service
    _service = service


async def portfolio_import_positions(
    csv_text: str,
    confirm: bool = False,
    user_id: str = "default",
    portfolio_name: str = "My Portfolio",
) -> dict[str, Any]:
    """Import holdings from the text of a broker's CSV positions export.

    Use this when the user has a file with several holdings. To enter one purchase, or
    to add shares to a ticker already held, use portfolio_add_position.

    Call it twice. The first call, with `confirm` left at False, saves nothing and
    returns a preview: show the user the positions, the skipped rows, and the
    warnings. After they agree, call it again with the same `csv_text` and
    `confirm=True`. That saves every position listed, or none if anything fails.

    It reads exports from Schwab, Fidelity, Interactive Brokers, and Vanguard's cost
    basis page, and any CSV with ticker, share count, and cost columns (for example
    `symbol,shares,cost per share`). Rows for the same ticker are combined at their
    average cost. Tickers already held are left unchanged and listed in
    `already_held`, so importing a file again is safe. Cash, options, bonds, short
    positions, non-dollar rows, and rows without a usable cost are skipped, each with
    its row number and reason. A market price is never used as the cost. The purchase
    date is set to today, and sectors are looked up on Yahoo Finance when saving.

    Returns `saved`, `message`, `counts`, `columns` (the headers that were used),
    `positions` (ticker, shares, average cost, total cost, and file rows),
    `already_held`, `skipped`, and `warnings`.

    Args:
        csv_text: The full text of the CSV file, headers included. Not a file path or
            URL: the server never opens files. At most 1,000,000 characters and 5,000
            lines.
        confirm: False returns a preview and saves nothing. True saves the positions.
            Default False.
        user_id: Label for the owner of the portfolio, matched exactly. Default
            "default". It is not a login.
        portfolio_name: Portfolio name, matched exactly, including upper and lower
            case. Default "My Portfolio". It is created if it does not exist.
    """
    try:
        if _service is None:
            raise RuntimeError("portfolio.tools: configure(service) was not called")
        result = await _service.import_positions(
            user_id, portfolio_name, csv_text, confirm
        )
        return {"status": "success", **result.model_dump(mode="json")}
    except Exception as exc:
        return {"status": "error", "error": str(exc)}
