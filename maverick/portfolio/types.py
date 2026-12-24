"""Portfolio payload types. Bottom layer: imports nothing from this domain."""

from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field

# Decimal places of the stored `PositionPayload` fields: `shares`, then
# `average_cost_basis` and `total_cost`. The ledger rounds to these
# (ROUND_HALF_UP) and `data.py`'s columns declare them, so every backend
# stores exactly what the ledger computed.
SHARES_SCALE = 8
COST_SCALE = 4


def clean_symbol(symbol: str) -> str:
    """A symbol as watchlists and the journal store it: trimmed and in upper
    case. Nothing else changes, so BRK.B and BRK-B stay different."""
    cleaned = symbol.strip().upper()
    if not cleaned:
        raise ValueError("symbol must not be blank")
    return cleaned


class PositionPayload(BaseModel):
    ticker: str
    shares: Decimal = Field(gt=0)
    average_cost_basis: Decimal = Field(gt=0)
    total_cost: Decimal = Field(gt=0)
    purchase_date: str
    notes: str | None = None
    sector: str | None = None


class PositionWithPrice(PositionPayload):
    current_price: float | None
    current_value: float | None
    unrealized_pnl: float | None
    unrealized_pnl_percent: float | None


class PortfolioMetrics(BaseModel):
    total_invested: Decimal
    total_value: float | None
    total_pnl: float | None
    total_pnl_percent: float | None
    position_count: int


class PortfolioSnapshot(BaseModel):
    user_id: str
    name: str
    positions: list[PositionWithPrice]
    metrics: PortfolioMetrics
    sector_exposure: dict[str, float]
    as_of: str


class RemoveResult(BaseModel):
    ticker: str
    shares_removed: Decimal
    position_fully_closed: bool


class ImportedPosition(BaseModel):
    """One holding built from a CSV import, before any sector lookup. `rows`
    are the file's line numbers that were combined into it."""

    ticker: str
    shares: Decimal
    average_cost_basis: Decimal
    total_cost: Decimal
    rows: list[int]


class SkippedRow(BaseModel):
    """A line, or a run of lines, that a CSV import left out, and why."""

    row: int
    end_row: int
    symbol: str | None = None
    reason: str


class DetectedColumns(BaseModel):
    """The header names a CSV import read, as the file spells them."""

    header_row: int
    symbol: str
    shares: str
    cost_per_share: str | None
    total_cost: str | None


class PositionImportResult(BaseModel):
    """A CSV import's preview, or what it saved when `saved` is true."""

    saved: bool
    message: str
    portfolio_name: str
    purchase_date: str
    counts: dict[str, int]
    columns: list[DetectedColumns]
    positions: list[ImportedPosition]
    already_held: list[str]
    skipped: list[SkippedRow]
    warnings: list[str]


class ComparisonResult(BaseModel):
    """Advisory-float comparison payload. Per-ticker metrics (performance,
    technical, volume, rankings) are nested dicts, not sub-models."""

    comparison: dict[str, dict[str, Any]]
    best_performer: str | None
    strongest_trend: str
    period_days: int
    as_of: str
    portfolio_context: dict[str, Any] | None = None


class CorrelationResult(BaseModel):
    """Advisory-float correlation payload."""

    matrix: dict[str, dict[str, float]]
    high_correlation_pairs: list[dict[str, Any]]
    hedges: list[dict[str, Any]]
    average_correlation: float
    diversification_score: float
    recommendation: str
    period_days: int
    data_points: int
    portfolio_context: dict[str, Any] | None = None


class RiskAnalysis(BaseModel):
    """Advisory-float risk-sizing payload for a single ticker."""

    ticker: str
    current_price: float
    atr: float
    risk_level: float
    position_sizing: dict[str, Any]
    stop_loss: dict[str, Any]
    entry_strategy: dict[str, Any]
    targets: dict[str, Any]
    analysis: dict[str, Any] | None = None
    existing_position: dict[str, Any] | None = None


class PositionExposure(BaseModel):
    """A position's risk-computation inputs: `risk.py`'s pure functions take
    lists of these, never `PositionPayload`/ledger types directly. `sector`
    defaults to "Unknown" for positions whose persisted sector is NULL."""

    symbol: str
    shares: float
    cost_basis: float
    current_price: float
    sector: str = "Unknown"


class RiskDashboard(BaseModel):
    """Advisory-float portfolio risk snapshot: total value, sector
    concentration, parametric VaR (95/99), and total unrealized P&L."""

    total_value: float
    sector_concentration: dict[str, float]
    max_sector_pct: float
    portfolio_var_95: float
    portfolio_var_99: float
    total_pnl: float
    position_count: int


class RiskDashboardResult(RiskDashboard):
    """The dashboard of a saved portfolio. `valued_at_cost` lists the holdings
    whose price could not be fetched, which count at average cost. The alerts
    and the position check have the same field."""

    valued_at_cost: list[str]


class PositionRiskImpact(BaseModel):
    """The prospective position's own contribution to the projected dashboard."""

    ticker: str
    shares: float
    price: float
    position_value: float
    pct_of_projected_portfolio: float


class PositionRiskCheck(BaseModel):
    """Pre-trade risk check: current vs. projected dashboard after merging
    in a prospective new (or added-to) position."""

    current: RiskDashboard
    projected: RiskDashboard
    new_position: PositionRiskImpact
    valued_at_cost: list[str] = Field(default_factory=list)


class RegimeAdjustedSizing(BaseModel):
    """Position size scaled by the detected market regime's risk multiplier."""

    shares: int
    position_value: float
    risk_amount: float
    regime_multiplier: float
    adjusted_risk_pct: float
    regime: str


class RiskAlert(BaseModel):
    """A single risk-threshold breach (concentration/sizing/drawdown), not persisted."""

    alert_type: str
    severity: str
    message: str
    details: dict[str, Any]


class RiskAlertsResult(BaseModel):
    """Service-tier carrier for the alerts tool. `position_count` is not part
    of the legacy tool's JSON payload -- it lets the tool distinguish "no
    positions" (legacy's `status: empty` branch) from "positions present,
    zero alerts" without a second portfolio read."""

    alert_count: int
    alerts: list[RiskAlert]
    position_count: int
    valued_at_cost: list[str] = Field(default_factory=list)


class WatchlistPayload(BaseModel):
    """A named watchlist row (`watchlists` table)."""

    id: int
    name: str
    description: str | None = None


class WatchlistItemPayload(BaseModel):
    """A single ticker row on a watchlist (`watchlist_items` table).
    `added_at` is an ISO 8601 string, not a `datetime` -- same convention as
    `PositionPayload.purchase_date`."""

    id: int
    watchlist_id: int
    symbol: str
    added_at: str | None = None
    notes: str | None = None


class WatchlistRemoveResult(BaseModel):
    """Whether a matching `(watchlist_id, symbol)` row was actually deleted
    -- honest reporting, unlike the legacy tool which always reported
    success regardless of whether a row existed."""

    watchlist_id: int
    symbol: str
    removed: bool


class WatchlistDeleteResult(BaseModel):
    """A deleted watchlist. `symbols_removed` counts its rows, so a symbol
    that was added twice counts twice."""

    watchlist_id: int
    name: str
    symbols_removed: int


class WatchlistBriefItem(BaseModel):
    """One symbol's entry in a watchlist intelligence brief. Legacy's
    `signals_active`/`has_upcoming_catalyst` fields are dropped: both read
    from subsystems retired in this same phase (the signal engine and
    catalyst tracking); `current_price` (live, via market_data) replaces
    them as the brief's added intelligence."""

    symbol: str
    days_on_watchlist: int | None
    notes: str | None
    current_price: float | None


class WatchlistBrief(BaseModel):
    watchlist_id: int
    count: int
    items: list[WatchlistBriefItem]


class JournalEntryPayload(BaseModel):
    """A single trade record (`journal_entries` table). `entry_date`/
    `exit_date` are ISO 8601 strings, not `datetime` -- same convention as
    `PositionPayload.purchase_date`. `r_multiple` is always `None`: legacy
    never computed it either (the column exists on the model but no legacy
    code path ever sets it), so this port carries the dead field forward
    rather than dropping it or inventing a computation."""

    id: int
    symbol: str
    side: str
    entry_price: float
    exit_price: float | None = None
    shares: float
    entry_date: str
    exit_date: str | None = None
    rationale: str | None = None
    tags: list[str] = Field(default_factory=list)
    pnl: float | None = None
    r_multiple: float | None = None
    notes: str | None = None
    status: str


class JournalTradeReview(JournalEntryPayload):
    """`JournalEntryPayload` plus the side-aware `pnl_pct` computed only for
    the review tool (legacy `journal_trade_review`)."""

    pnl_pct: float | None = None


class StrategyPerformancePayload(BaseModel):
    """Aggregated performance for a strategy tag (`strategy_performance`
    table), persisted and recomputed when a tagged trade closes, or when a
    closed one is corrected or deleted. A tag without closed trades has no
    row (the service layer reports `found: False`).

    `profit_factor` is None when the tag has no losing trades: there is no
    loss to divide by."""

    strategy_tag: str
    period: str
    win_count: int
    loss_count: int
    total_pnl: float
    avg_win: float
    avg_loss: float
    expectancy: float
    profit_factor: float | None
