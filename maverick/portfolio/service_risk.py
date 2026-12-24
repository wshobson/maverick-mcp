"""Risk-dashboard orchestration, split out of `service.py` to stay under the
package's 500-line file-size cap (`tests/structure/test_harness_rules.py`).

Same layer as `service.py` in the layers contract (`service : service_risk`
-- non-independent, each may import the other) and follows the same shape:
this module owns the risk-specific I/O sequencing (SPY history for regime
detection) while `PortfolioService` does its own position/price reads and
passes the results in here, so `risk.py` stays pure either way.
"""

from datetime import date, timedelta
from decimal import Decimal

from maverick.market_data.service import MarketDataService
from maverick.platform.telemetry import get_logger
from maverick.portfolio import risk
from maverick.portfolio.config import PortfolioSettings
from maverick.portfolio.types import (
    PositionExposure,
    PositionPayload,
    PositionRiskCheck,
    RegimeAdjustedSizing,
    RiskAlertsResult,
    RiskDashboardResult,
)

logger = get_logger(__name__)

_NO_REGIME = "The market regime could not be determined, so no size was calculated"


async def resolve_sector(market_data: MarketDataService, ticker: str) -> str | None:
    """Best-effort GICS sector for `ticker` via fundamentals; any provider
    failure returns None (the position write must never depend on yfinance),
    and an empty/whitespace sector normalizes to None."""
    try:
        fundamentals = await market_data.get_fundamentals(ticker)
        sector = fundamentals.company.sector
        if sector is None:
            return None
        return sector.strip() or None
    except Exception:
        logger.warning(
            "portfolio: failed to fetch sector for %s, storing None",
            ticker,
            exc_info=True,
        )
        return None


def positions_to_exposures(
    positions: list[PositionPayload], prices: dict[str, Decimal]
) -> list[PositionExposure]:
    """`PositionPayload`s plus resolved prices -> `PositionExposure`s. A
    ticker missing from `prices` (failed quote) falls back to its own
    average cost basis -- never dropped, unlike `get_portfolio`'s None
    price fields -- matching the legacy risk-dashboard router's position
    fetch. A position whose persisted sector is NULL stays in the
    "Unknown" dashboard bucket."""
    return [
        PositionExposure(
            symbol=position.ticker,
            shares=float(position.shares),
            cost_basis=float(position.average_cost_basis),
            current_price=float(
                prices.get(position.ticker, position.average_cost_basis)
            ),
            sector=position.sector or "Unknown",
        )
        for position in positions
    ]


def _valued_at_cost(
    positions: list[PositionPayload], prices: dict[str, Decimal]
) -> list[str]:
    """Tickers for which `positions_to_exposures` uses the average cost."""
    return [p.ticker for p in positions if p.ticker not in prices]


def get_risk_dashboard(
    positions: list[PositionPayload],
    prices: dict[str, Decimal],
    settings: PortfolioSettings,
) -> RiskDashboardResult:
    exposures = positions_to_exposures(positions, prices)
    return RiskDashboardResult(
        **risk.compute_dashboard(exposures, settings).model_dump(),
        valued_at_cost=_valued_at_cost(positions, prices),
    )


def check_position_risk(
    positions: list[PositionPayload],
    prices: dict[str, Decimal],
    ticker: str,
    shares: float,
    entry_price: float,
    settings: PortfolioSettings,
    new_sector: str | None = None,
) -> PositionRiskCheck:
    exposures = positions_to_exposures(positions, prices)
    result = risk.check_position_risk(
        exposures, ticker, shares, entry_price, settings, new_sector
    )
    return result.model_copy(
        update={"valued_at_cost": _valued_at_cost(positions, prices)}
    )


async def detect_market_regime(
    market_data: MarketDataService, settings: PortfolioSettings
) -> str:
    """SPY-based market regime. Raises `ValueError` when SPY prices cannot be
    fetched or are too few to classify. The legacy router reported "bull" then,
    which sized a trade at full risk on no evidence."""
    start = date.today() - timedelta(days=settings.risk_regime_lookback_days)
    try:
        # The user did not ask for SPY, so keep it out of the symbols they
        # screen by default.
        frame = await market_data.get_price_history(
            "SPY", start, None, auto_loaded=True
        )
    except Exception as exc:
        raise ValueError(
            f"{_NO_REGIME}: SPY prices could not be fetched ({exc})"
        ) from exc

    closes = frame["Close"].dropna() if "Close" in frame.columns else ()
    if len(closes) < risk.MIN_REGIME_CLOSES:
        raise ValueError(
            f"{_NO_REGIME}: it needs {risk.MIN_REGIME_CLOSES} daily SPY prices "
            f"and found {len(closes)}"
        )
    classification = risk.classify_regime(closes, settings.risk_regime_default_vix)
    return str(classification["regime"])


async def get_regime_adjusted_sizing(
    market_data: MarketDataService,
    settings: PortfolioSettings,
    account_size: float,
    entry_price: float,
    stop_loss: float,
    risk_pct: float,
) -> RegimeAdjustedSizing:
    risk.validate_regime_sizing_inputs(account_size, entry_price, stop_loss, risk_pct)
    regime = await detect_market_regime(market_data, settings)
    return risk.regime_adjusted_size(
        account_size, entry_price, stop_loss, risk_pct, regime, settings
    )


def get_risk_alerts(
    positions: list[PositionPayload],
    prices: dict[str, Decimal],
    settings: PortfolioSettings,
) -> RiskAlertsResult:
    exposures = positions_to_exposures(positions, prices)
    alerts = risk.generate_alerts(exposures, settings)
    return RiskAlertsResult(
        alert_count=len(alerts),
        alerts=alerts,
        position_count=len(exposures),
        valued_at_cost=_valued_at_cost(positions, prices),
    )
