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
    """Suggest a share count, stop, and target for one stock from its volatility.

    Use this when the user has a ticker but no stop price. If they have an entry, a
    stop, and an account size, use portfolio_get_regime_adjusted_sizing. To see how a
    planned purchase would change the portfolio use portfolio_check_position_risk.

    It uses the latest daily price and the 20-day average true range (ATR). With r =
    risk_level / 100, the stop is price - ATR x (2 - r) and the target is price + ATR
    x 3 x r. The share count risks at most 1 percent x r of an assumed $100,000
    account (a server setting, not the user's balance) and never costs more than that
    account. Long positions only.

    Returns `current_price`, `atr`, `position_sizing` (shares, value, percent of the
    assumed account), `stop_loss` (price, percent below the current price, dollars at
    risk), `entry_strategy` (three entry prices, down to 1 ATR below), `targets`
    (price, and reward divided by risk), and `existing_position` with cost, profit or
    loss, and a comment from a fixed rule if the ticker is held, else null. A stock
    with under 20 daily prices returns an error.

    Args:
        ticker: Stock or ETF symbol, for example AAPL, SPY, or BRK.B. Symbols with an
            exchange suffix, such as VOD.L, are rejected.
        risk_level: 0 to 100. Default 50. A higher level risks more cash, with a
            closer stop and a farther target. 0 returns 0 shares.
        user_id: Label for the owner of the portfolio, matched exactly. Default
            "default". It is not a login.
        portfolio_name: Portfolio name, matched exactly, including upper and lower
            case. Default "My Portfolio". Used only to fill `existing_position`.
    """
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
    """Compare price performance, trend, and volume across two or more stocks.

    Use this for "which has done better". To see whether stocks move together use
    portfolio_correlation_analysis. For one stock in depth use
    technical_get_full_technical_analysis.

    Returns `comparison`, keyed by ticker: latest daily price; price change, high,
    low, and annualized volatility over the period (changes and volatility in
    percent); 14-day RSI; a trend score from 0 (down) to 3 (up); latest and average
    volume and the percent change from 21 trading days earlier; and ranks. It also
    returns `best_performer` and `strongest_trend`. A price change or volatility that
    cannot be calculated, from too few days or a stored price of 0, is null, and a
    ticker without a price change ranks last.

    Prices are daily, adjusted for splits and dividends, fetched from Yahoo Finance,
    and stored locally. If any ticker has no price data, the whole call returns an
    error. A stock listed for less than the period is measured over the days it has.

    Args:
        tickers: Two or more symbols, for example ["AAPL", "MSFT"]. Symbols with an
            exchange suffix, such as VOD.L, are rejected. Default: every ticker in the
            saved portfolio, which must hold at least two.
        days: Number of most recent trading days to compare, 1 or more. Default 90.
            Use 22 or more: with fewer the volume change is 0, and under 14 the RSI is
            null.
        user_id: Label for the owner of the portfolio, matched exactly. Default
            "default". It is not a login.
        portfolio_name: Portfolio name, matched exactly, including upper and lower
            case. Default "My Portfolio". Used only when `tickers` is omitted.
    """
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
    """Measure how closely the daily returns of two or more stocks move together.

    Use this for "is my portfolio diversified" or to find holdings that duplicate each
    other. It ignores position sizes: for sector weights use
    portfolio_get_risk_dashboard. To compare returns and trend use
    portfolio_compare_tickers.

    Returns `matrix`, the correlation of each pair from -1 to 1;
    `high_correlation_pairs` (above 0.7); `hedges` (below -0.3);
    `average_correlation`; `diversification_score`, which is (1 - average correlation)
    x 100, so higher means less related; and `data_points`, the number of daily
    returns used.

    Prices are daily, fetched from Yahoo Finance, and stored locally. Only days on
    which every ticker has a price count, so one recent listing shortens the period
    for all. A ticker with no price data is left out without a warning, so check the
    keys of `matrix`. Fewer than two tickers with data, or fewer than 30 shared
    returns, returns an error.

    Args:
        tickers: Two or more symbols, for example ["AAPL", "XOM"]. Symbols with an
            exchange suffix, such as VOD.L, are rejected. Default: every ticker in the
            saved portfolio, which must hold at least two.
        days: Number of most recent trading days to use, at least 31. Default 252,
            about one year.
        user_id: Label for the owner of the portfolio, matched exactly. Default
            "default". It is not a login.
        portfolio_name: Portfolio name, matched exactly, including upper and lower
            case. Default "My Portfolio". Used only when `tickers` is omitted.
    """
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
    """Measure a saved portfolio's sector concentration and value at risk (VaR).

    Use this for the size of the risk in the holdings as a whole. For each position's
    price and profit use portfolio_get_my_portfolio. For a list of broken risk limits
    use portfolio_get_risk_alerts. To test a purchase first use
    portfolio_check_position_risk.

    Returns `total_value`; `sector_concentration`, each sector's share as a fraction,
    and `max_sector_pct`, the largest; `portfolio_var_95` and `portfolio_var_99`;
    `total_pnl`, the unrealized profit or loss; and `position_count`. Amounts are in
    dollars.

    VaR is a rough estimate of the one-day loss exceeded on 5 or 1 percent of days. It
    assumes that every holding has the same 2 percent daily volatility and that
    holdings move independently: 1.645 (or 2.326) x 2 percent x total value x the
    square root of the summed squared weights. It does not use price history, and
    holdings that move together can lose more.

    Prices come from Yahoo Finance and are cached for about a minute. A holding whose
    price cannot be fetched is counted at average cost and listed in `valued_at_cost`.
    Holdings with no saved sector are grouped as "Unknown".

    Args:
        user_id: Label for the owner of the portfolio, matched exactly. Default
            "default". It is not a login.
        portfolio_name: Portfolio name, matched exactly, including upper and lower
            case. Default "My Portfolio". A name with no saved positions returns
            `status` "empty".
    """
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
    """Preview how buying a stock would change a saved portfolio's risk.

    Use this when the user has a share count and price in mind. Nothing is saved or
    ordered. To work out a share count first, use portfolio_risk_adjusted_analysis
    (from volatility) or portfolio_get_regime_adjusted_sizing (from a stop price). To
    record the purchase afterwards use portfolio_add_position.

    Returns `current` and `projected`, each with the total value, sector shares, value
    at risk, and profit or loss that portfolio_get_risk_dashboard returns, and
    `new_position` with the cost of the purchase and its fraction of the projected
    portfolio. It gives no pass or fail: compare the two.

    If the ticker is already held, the shares are merged and the whole holding is
    valued at `entry_price` in `projected`. Current prices and the stock's sector come
    from Yahoo Finance. A holding whose price cannot be fetched is counted at average
    cost and listed in `valued_at_cost`.

    Args:
        ticker: Stock or ETF symbol, for example AAPL, SPY, or BRK.B. Symbols with an
            exchange suffix, such as VOD.L, are rejected.
        shares: Number of shares to buy, above 0. Fractions are allowed.
        entry_price: Expected price per share in dollars, above 0.
        user_id: Label for the owner of the portfolio, matched exactly. Default
            "default". It is not a login.
        portfolio_name: Portfolio name, matched exactly, including upper and lower
            case. Default "My Portfolio". A name with no saved positions is treated as
            an empty portfolio.
    """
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
    """Calculate a share count from an account size, entry, stop, and market regime.

    Use this when the user knows where they would exit. Without a stop price use
    portfolio_risk_adjusted_analysis, which derives one from volatility. It does not
    read the saved portfolio: to see the effect on that, pass the result to
    portfolio_check_position_risk.

    Shares = account_size x risk_pct percent x multiplier / distance from entry to
    stop, rounded down. The multiplier is 1.0 in a bull market, 0.75 when choppy or
    transitional, and 0.5 in a bear market. The regime comes from the last 90 calendar
    days of SPY: its 20-day and 50-day averages and 10-day change. Volatility is a
    fixed assumption (VIX 20 unless configured otherwise), not a live reading. If SPY
    prices cannot be fetched, or cover fewer than 51 trading days, the call returns an
    error and no size.

    Returns `shares`, `position_value`, `risk_amount` (dollars at risk after scaling),
    `regime_multiplier`, `adjusted_risk_pct`, and `regime`. Shares are not capped by
    the account: with a close stop, `position_value` can exceed `account_size`.

    Args:
        account_size: Account value in dollars, above 0.
        entry_price: Planned price per share in dollars, above 0.
        stop_loss: Exit price per share in dollars, above 0. Below the entry for a
            long position, above it for a short one. A stop equal to the entry returns
            0 shares.
        risk_pct: Percent of the account to risk before scaling, so 2.0 means 2
            percent. Default 2.0. 0 returns 0 shares, and negative values are
            rejected.
    """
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
    """Check a saved portfolio against preset risk limits and list the breaches.

    Use this for "is anything wrong with my portfolio". For the figures behind it use
    portfolio_get_risk_dashboard. For each holding's price and profit use
    portfolio_get_my_portfolio.

    The limits, unless the server is configured otherwise: a sector above 30 percent
    of total value (warning) or 50 percent (critical), one position above 20 percent
    (warning), and a total value more than 10 percent below what was paid (warning).
    With four or fewer holdings, at least one always breaks the position limit.

    Returns `alert_count` and `alerts`, each with `alert_type` ("concentration",
    "sizing", or "drawdown"), `severity`, `message`, and `details`. A count of 0 means
    that no limit is broken. Limits are checked only when this is called; nothing is
    saved and no notification is sent.

    Prices come from Yahoo Finance and are cached for about a minute. A holding whose
    price cannot be fetched is counted at average cost, which can hide a loss, and
    listed in `valued_at_cost`. Holdings with no saved sector are left out of the
    sector check.

    Args:
        user_id: Label for the owner of the portfolio, matched exactly. Default
            "default". It is not a login.
        portfolio_name: Portfolio name, matched exactly, including upper and lower
            case. Default "My Portfolio". A name with no saved positions returns
            `status` "empty".
    """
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
            "valued_at_cost": result.valued_at_cost,
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}
