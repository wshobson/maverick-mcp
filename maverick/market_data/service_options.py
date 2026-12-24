"""Options chains with estimated Greeks, split out of `service_company.py` to
stay under the package's 500-line file-size cap.
"""

from datetime import UTC, date, datetime, time, timedelta
from typing import Any

from maverick.market_data.fetchers import info_price
from maverick.market_data.greeks import black_scholes_greeks
from maverick.market_data.service_company import (
    NEW_YORK,
    CompanyDataMixin,
    choice,
    clamp,
    percent,
    symbol_of,
)
from maverick.market_data.types_company import (
    GreeksInputs,
    OptionContract,
    OptionsChain,
)
from maverick.platform.cache import generate_cache_key

MAX_STRIKES = 30

_OPTIONS_CLOSE = time(16)

# Below this, Yahoo's implied volatility is a placeholder such as 0.00001.
_MIN_IMPLIED_VOLATILITY = 0.01

_TREASURY_BILL = "^IRX"

_GREEKS_NOTE = (
    "Delta, gamma, theta, and vega are Maverick's own Black-Scholes estimates "
    "from Yahoo's implied volatility, not exchange data. The model assumes "
    "exercise only at expiration, but most US stock options allow it earlier."
)


def _usable_volatility(contract: dict[str, Any]) -> float | None:
    """Yahoo's implied volatility, or None when it is only a placeholder.

    With no bid and no ask there is nothing to imply a volatility from, but
    Yahoo still sends a normal-looking number (0.5, 0.25, or 0.125).
    """
    volatility = contract["implied_volatility"]
    if volatility is None or volatility < _MIN_IMPLIED_VOLATILITY:
        return None
    return volatility if contract["bid"] or contract["ask"] else None


def _option_contract(
    raw: dict[str, Any], inputs: GreeksInputs, *, is_call: bool
) -> OptionContract:
    volatility = _usable_volatility(raw)
    greeks = black_scholes_greeks(
        is_call=is_call,
        spot=inputs.underlying_price,
        strike=raw["strike"],
        years=inputs.years_to_expiry,
        rate=inputs.risk_free_rate_percent / 100,
        dividend_yield=inputs.dividend_yield_percent / 100,
        volatility=volatility,
    )
    return OptionContract(
        **{name: value for name, value in raw.items() if name != "implied_volatility"},
        implied_volatility_percent=percent(volatility),
        delta=round(greeks.delta, 4) if greeks else None,
        gamma=round(greeks.gamma, 5) if greeks else None,
        theta=round(greeks.theta_per_day, 4) if greeks else None,
        vega=round(greeks.vega_per_point, 4) if greeks else None,
    )


def _notes(
    contracts: list[OptionContract],
    inputs: GreeksInputs,
    market_state: str | None,
    expired: bool,
) -> list[str]:
    """What the caller needs to know about null Greeks and old quotes."""
    notes = []
    unusable = sum(c.implied_volatility_percent is None for c in contracts)
    if expired:
        notes.append(
            "This expiration expires today or has passed, so its Greeks are null. "
            "Pass a later one from expirations to get them."
        )
    elif inputs.underlying_price is None:
        notes.append(
            "Yahoo sent no price for the underlying, so the Greeks are null and "
            "the strikes shown are the middle of the listed range, not the ones "
            "nearest the price."
        )
    elif unusable:
        notes.append(
            f"{unusable} of {len(contracts)} contracts have no bid or ask, or no "
            "usable implied volatility from Yahoo, so their Greeks are null."
        )
    if market_state is not None and market_state != "REGULAR":
        notes.append(
            f"The market is not open (Yahoo's state is {market_state}), so quotes "
            "can be old or missing."
        )
    return notes


class OptionsMixin(CompanyDataMixin):
    """The options read, and the interest rate its Greeks need."""

    async def _risk_free_rate(self) -> tuple[float, str]:
        """The rate in percent, and where it came from."""
        key = generate_cache_key("md_risk_free_rate")
        rate = await self._cache.get(key)
        if rate is None:
            fallback = self._settings.risk_free_rate_fallback_percent
            try:
                rate = info_price(await self._yf.info(_TREASURY_BILL))
            except Exception:
                return fallback, f"fixed fallback; Yahoo's {_TREASURY_BILL} read failed"
            if rate is None:
                return fallback, f"fixed fallback; Yahoo's {_TREASURY_BILL} had no rate"
            await self._cache.set(key, rate, ttl=self._settings.company_ttl_seconds)
        return rate, f"13-week US Treasury bill (Yahoo {_TREASURY_BILL})"

    async def get_options_chain(
        self,
        symbol: str,
        expiration: str | None = None,
        option_type: str = "both",
        max_strikes: int = 10,
    ) -> OptionsChain:
        symbol = symbol_of(symbol)
        side = choice("option_type", option_type, ("both", "calls", "puts"))
        if expiration is not None:
            try:
                expiration = date.fromisoformat(expiration.strip()).isoformat()
            except ValueError:
                raise ValueError(
                    f"expiration must be a YYYY-MM-DD date; got {expiration!r}"
                ) from None
        now = self._clock().astimezone(NEW_YORK)
        today = now.date().isoformat()
        record = await self._company_record(
            "options",
            symbol,
            lambda yahoo_symbol: self._company.options(yahoo_symbol, expiration, today),
            what="listed options",
            ttl=self._settings.options_ttl_seconds,
            no_data_hint=lambda _: "Yahoo mostly covers options on US-listed stocks.",
            # The default moves at midnight in New York, so the date is in its key.
            expiration=expiration or f"after {today}",
        )
        raw = record["data"]
        if raw["expiration"] is None:
            raise ValueError(
                f"{symbol} has no options expiring on {expiration}. Listed "
                f"expirations: {', '.join(raw['expirations'])}"
            )

        underlying = raw["underlying"]
        price = underlying["price"]
        rate, rate_source = await self._risk_free_rate()
        expires = date.fromisoformat(raw["expiration"])
        # Both in UTC: within one time zone, Python subtracts wall-clock times and
        # is an hour off across a daylight saving change.
        close = datetime.combine(expires, _OPTIONS_CLOSE, NEW_YORK)
        left = close.astimezone(UTC) - now.astimezone(UTC)
        expired = expires <= now.date()
        inputs = GreeksInputs(
            underlying_price=price,
            risk_free_rate_percent=rate,
            risk_free_rate_source=rate_source,
            dividend_yield_percent=underlying["dividend_yield_percent"] or 0,
            years_to_expiry=None if expired else round(left / timedelta(days=365), 6),
        )

        calls = raw["calls"] if side != "puts" else []
        puts = raw["puts"] if side != "calls" else []
        strikes = sorted({contract["strike"] for contract in calls + puts})
        center = price
        if center is None and strikes:
            center = strikes[len(strikes) // 2]
        nearest = sorted(strikes, key=lambda strike: abs(strike - center))
        shown = set(nearest[: clamp(max_strikes, MAX_STRIKES)])
        shown_calls, shown_puts = (
            [
                _option_contract(contract, inputs, is_call=is_call)
                for contract in side_contracts
                if contract["strike"] in shown
            ]
            for side_contracts, is_call in ((calls, True), (puts, False))
        )
        return OptionsChain(
            symbol=symbol,
            underlying_price=price,
            currency=underlying["currency"],
            market_state=underlying["market_state"],
            expiration=raw["expiration"],
            expirations=raw["expirations"],
            strikes_available=len(strikes),
            calls=shown_calls,
            puts=shown_puts,
            greeks_note=_GREEKS_NOTE,
            greeks_inputs=inputs,
            notes=_notes(
                shown_calls + shown_puts, inputs, underlying["market_state"], expired
            ),
            fetched_at=record["fetched_at"],
        )
