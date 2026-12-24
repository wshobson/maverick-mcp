"""Tests for maverick.market_data.greeks.

Checked three ways: against the worked call example in Hull, "Options,
Futures, and Other Derivatives"; against put-call parity; and against
numerical derivatives of a pricing formula written only in this file.
"""

import math
from statistics import NormalDist
from typing import Any

import pytest

from maverick.market_data.greeks import black_scholes_greeks

_N = NormalDist()

# Hull's running example: a call on a stock that pays no dividend.
HULL_CALL: dict[str, Any] = {
    "is_call": True,
    "spot": 49.0,
    "strike": 50.0,
    "years": 0.3846,
    "rate": 0.05,
    "dividend_yield": 0.0,
    "volatility": 0.20,
}
DIVIDEND_PUT: dict[str, Any] = {
    "is_call": False,
    "spot": 305.0,
    "strike": 300.0,
    "years": 4 / 12,
    "rate": 0.08,
    "dividend_yield": 0.03,
    "volatility": 0.25,
}


def _price(is_call, spot, strike, years, rate, dividend_yield, volatility) -> float:
    root = volatility * math.sqrt(years)
    d1 = (
        math.log(spot / strike)
        + (rate - dividend_yield + volatility * volatility / 2) * years
    ) / root
    d2 = d1 - root
    forward_spot = spot * math.exp(-dividend_yield * years)
    discounted = strike * math.exp(-rate * years)
    if is_call:
        return forward_spot * _N.cdf(d1) - discounted * _N.cdf(d2)
    return discounted * _N.cdf(-d2) - forward_spot * _N.cdf(-d1)


def test_call_matches_hull_textbook_values():
    greeks = black_scholes_greeks(**HULL_CALL)

    assert greeks is not None
    assert greeks.delta == pytest.approx(0.522, abs=0.0005)
    assert greeks.gamma == pytest.approx(0.066, abs=0.0005)
    assert greeks.theta_per_day == pytest.approx(-0.0118, abs=0.00005)
    assert greeks.vega_per_point == pytest.approx(0.121, abs=0.0005)


@pytest.mark.parametrize("base", [HULL_CALL, DIVIDEND_PUT])
@pytest.mark.parametrize("strike_ratio", [0.7, 1.0, 1.4])
def test_put_call_parity(base, strike_ratio):
    """C - P = S e^(-qT) - K e^(-rT), so each Greek's call-put gap is known."""
    inputs = {**base, "strike": base["spot"] * strike_ratio}
    call = black_scholes_greeks(**{**inputs, "is_call": True})
    put = black_scholes_greeks(**{**inputs, "is_call": False})

    assert call is not None and put is not None
    spot = inputs["spot"] * math.exp(-inputs["dividend_yield"] * inputs["years"])
    strike = inputs["strike"] * math.exp(-inputs["rate"] * inputs["years"])
    assert call.delta - put.delta == pytest.approx(spot / inputs["spot"])
    assert call.gamma == pytest.approx(put.gamma)
    assert call.vega_per_point == pytest.approx(put.vega_per_point)
    assert (call.theta_per_day - put.theta_per_day) * 365 == pytest.approx(
        inputs["dividend_yield"] * spot - inputs["rate"] * strike
    )


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("strike", [250.0, 305.0, 380.0])
def test_greeks_are_the_derivatives_of_the_price(is_call, strike):
    inputs = {**DIVIDEND_PUT, "is_call": is_call, "strike": strike}
    greeks = black_scholes_greeks(**inputs)
    assert greeks is not None

    def price(**changes):
        return _price(**{**inputs, **changes})

    spot, years, vol = inputs["spot"], inputs["years"], inputs["volatility"]
    h = 0.01
    delta = (price(spot=spot + h) - price(spot=spot - h)) / (2 * h)
    gamma = (price(spot=spot + h) - 2 * price() + price(spot=spot - h)) / h**2
    # Theta is the change as time passes, so as the years left get smaller.
    theta = -(price(years=years + 1e-5) - price(years=years - 1e-5)) / 2e-5
    vega = (price(volatility=vol + 1e-5) - price(volatility=vol - 1e-5)) / 2e-5

    assert greeks.delta == pytest.approx(delta, rel=1e-5)
    assert greeks.gamma == pytest.approx(gamma, rel=1e-3)
    assert greeks.theta_per_day == pytest.approx(theta / 365, rel=1e-4)
    assert greeks.vega_per_point == pytest.approx(vega / 100, rel=1e-4)


@pytest.mark.parametrize("name", ["spot", "strike", "years", "volatility"])
@pytest.mark.parametrize("bad", [None, 0.0, -1.0, math.nan, math.inf])
def test_unusable_inputs_give_none(name, bad):
    assert black_scholes_greeks(**{**HULL_CALL, name: bad}) is None


def test_extreme_but_valid_inputs_stay_finite():
    for changes in (
        {"years": 1e-7},
        {"volatility": 1e-4},
        {"strike": 1e-3},
        {"strike": 1e6},
        {"volatility": 50.0, "years": 3.0},
    ):
        inputs: dict[str, Any] = {**HULL_CALL, **changes}
        greeks = black_scholes_greeks(**inputs)
        assert greeks is None or all(math.isfinite(v) for v in greeks)
