"""Black-Scholes option Greeks. Pure math: imports nothing from this domain."""

import math
from statistics import NormalDist
from typing import NamedTuple

_NORMAL = NormalDist()
_DAYS_PER_YEAR = 365


class Greeks(NamedTuple):
    """`theta_per_day` is the price change per calendar day, and
    `vega_per_point` the change per percentage point of volatility."""

    delta: float
    gamma: float
    theta_per_day: float
    vega_per_point: float


def black_scholes_greeks(
    *,
    is_call: bool,
    spot: float | None,
    strike: float | None,
    years: float | None,
    rate: float,
    dividend_yield: float,
    volatility: float | None,
) -> Greeks | None:
    """European-option Greeks with a continuous dividend yield (Merton's form).

    Rates, the yield, and volatility are fractions per year (0.05 is 5%).
    Returns None when an input is missing, not finite, or not positive, or
    when the result is not finite.
    """
    if spot is None or strike is None or years is None or volatility is None:
        return None
    if not all(math.isfinite(x) and x > 0 for x in (spot, strike, years, volatility)):
        return None

    root = volatility * math.sqrt(years)
    d1 = (
        math.log(spot / strike)
        + (rate - dividend_yield + volatility * volatility / 2) * years
    ) / root
    d2 = d1 - root
    spot_pv = spot * math.exp(-dividend_yield * years)
    strike_pv = strike * math.exp(-rate * years)
    density = _NORMAL.pdf(d1)

    sign = 1 if is_call else -1
    decay = -spot_pv * density * volatility / (2 * math.sqrt(years))
    carry = sign * (
        dividend_yield * spot_pv * _NORMAL.cdf(sign * d1)
        - rate * strike_pv * _NORMAL.cdf(sign * d2)
    )
    greeks = Greeks(
        delta=sign * spot_pv / spot * _NORMAL.cdf(sign * d1),
        gamma=spot_pv * density / (spot * spot * root),
        theta_per_day=(decay + carry) / _DAYS_PER_YEAR,
        vega_per_point=spot_pv * density * math.sqrt(years) / 100,
    )
    return greeks if all(math.isfinite(value) for value in greeks) else None
