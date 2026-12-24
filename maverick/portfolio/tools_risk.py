"""Risk, sizing, and comparison MCP tools, split out of `tools.py` to stay under the package's
500-line-per-file cap (`tests/structure/test_harness_rules.py`). Same layer
as `tools.py`, which registers them and forwards the service to `configure`
here (`tools_journal.py` is wired the same way).
"""

from typing import Any

from maverick.portfolio.service import PortfolioService

_service: PortfolioService | None = None


def configure(service: PortfolioService | None) -> None:
    global _service
    _service = service


def _require_service() -> PortfolioService:
    if _service is None:
        raise RuntimeError("portfolio.tools: configure(service) was not called")
    return _service


async def portfolio_risk_adjusted_analysis(
    ticker: str,
    risk_level: float = 50.0,
    user_id: str = "default",
    portfolio_name: str = "My Portfolio",
) -> dict[str, Any]:
    """ATR-based position sizing/stop/target for `ticker`, plus an
    existing-position block if `portfolio_name` already holds it."""
    try:
        service = _require_service()
        result = await service.risk_adjusted_analysis(
            user_id, portfolio_name, ticker, risk_level
        )
        payload = result.model_dump(mode="json")
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_compare_tickers(
    tickers: list[str] | None = None,
    days: int | None = None,
    user_id: str = "default",
    portfolio_name: str = "My Portfolio",
) -> dict[str, Any]:
    """Side-by-side comparison of `tickers`, or of `portfolio_name`'s
    holdings when `tickers` is omitted (requires >= 2 holdings)."""
    try:
        service = _require_service()
        result = await service.compare_tickers(user_id, portfolio_name, tickers, days)
        payload = result.model_dump(mode="json")
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_correlation_analysis(
    tickers: list[str] | None = None,
    days: int | None = None,
    user_id: str = "default",
    portfolio_name: str = "My Portfolio",
) -> dict[str, Any]:
    """Correlation matrix and diversification metrics for `tickers`, or for
    `portfolio_name`'s holdings when `tickers` is omitted (requires >= 2
    holdings)."""
    try:
        service = _require_service()
        result = await service.correlation_analysis(
            user_id, portfolio_name, tickers, days
        )
        payload = result.model_dump(mode="json")
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_get_risk_dashboard(
    user_id: str = "default",
    portfolio_name: str = "My Portfolio",
) -> dict[str, Any]:
    """Full risk dashboard for `portfolio_name`: total value, sector
    concentration, parametric VaR (95/99), and total unrealized P&L."""
    try:
        service = _require_service()
        result = await service.get_risk_dashboard(user_id, portfolio_name)
        if result.position_count == 0:
            return {
                "status": "empty",
                "message": f"No positions found in portfolio '{portfolio_name}'",
                "portfolio_name": portfolio_name,
            }
        payload = result.model_dump(mode="json")
        payload["status"] = "success"
        payload["portfolio_name"] = portfolio_name
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_check_position_risk(
    ticker: str,
    shares: float,
    entry_price: float,
    user_id: str = "default",
    portfolio_name: str = "My Portfolio",
) -> dict[str, Any]:
    """Pre-trade risk check: current vs. projected portfolio risk if
    `shares` of `ticker` were added at `entry_price`."""
    try:
        service = _require_service()
        result = await service.check_position_risk(
            user_id, portfolio_name, ticker, shares, entry_price
        )
        payload = result.model_dump(mode="json")
        payload["status"] = "success"
        payload["portfolio_name"] = portfolio_name
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_get_regime_adjusted_sizing(
    account_size: float,
    entry_price: float,
    stop_loss: float,
    risk_pct: float = 2.0,
) -> dict[str, Any]:
    """Position size scaled by the current SPY-detected market regime
    (bull = full risk, choppy/transitional = 75%, bear = 50%)."""
    try:
        service = _require_service()
        result = await service.get_regime_adjusted_sizing(
            account_size, entry_price, stop_loss, risk_pct
        )
        payload = result.model_dump(mode="json")
        payload["status"] = "success"
        return payload
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


async def portfolio_get_risk_alerts(
    user_id: str = "default",
    portfolio_name: str = "My Portfolio",
) -> dict[str, Any]:
    """Current risk alerts for `portfolio_name`: sector concentration,
    oversized positions, and portfolio drawdown threshold breaches."""
    try:
        service = _require_service()
        result = await service.get_risk_alerts(user_id, portfolio_name)
        if result.position_count == 0:
            return {
                "status": "empty",
                "message": f"No positions found in portfolio '{portfolio_name}'",
                "portfolio_name": portfolio_name,
                "alerts": [],
            }
        return {
            "status": "success",
            "portfolio_name": portfolio_name,
            "alert_count": result.alert_count,
            "alerts": [alert.model_dump(mode="json") for alert in result.alerts],
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}
