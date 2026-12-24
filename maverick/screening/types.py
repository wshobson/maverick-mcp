"""Screening payload types. Bottom layer: imports nothing from this domain."""

from typing import Literal

from pydantic import BaseModel

ScreenName = Literal["bullish", "bearish", "supply_demand"]
UniverseName = Literal["combined", "local"]


class ScreeningResult(BaseModel):
    symbol: str
    screen: ScreenName
    date_analyzed: str
    close: float
    combined_score: int
    momentum_score: float | None
    indicators: dict[str, float | None]
    flags: dict[str, bool]
    reason: str


class AllScreeningResults(BaseModel):
    bullish: list[ScreeningResult]
    bearish: list[ScreeningResult]
    supply_demand: list[ScreeningResult]
    date_analyzed: str | None = None


class LastRun(BaseModel):
    """The newest run of one screen. A run in which nothing qualified counts."""

    date_analyzed: str
    symbols_qualified: int


class ScreenUniverse(BaseModel):
    """The symbols one run screened, and where they came from.

    `used` is "local" when a "combined" run added no large caps: Yahoo's
    screener failed or gave none, the user had loaded them all already, or the
    user's own symbols fill the limit. `note` then says why. It also says when
    the user has loaded more symbols than one run screens.
    """

    requested: UniverseName
    used: UniverseName
    symbols_local: int
    symbols_large_cap: int
    note: str | None = None


class ScreenRun(BaseModel):
    screen: ScreenName
    symbols_screened: int
    symbols_qualified: int
    symbols_failed: int
    date_analyzed: str
    duration_seconds: float
    universe: ScreenUniverse


class ScreeningCriteria(BaseModel):
    min_momentum_score: float | None = None
    min_volume: int | None = None
    max_price: float | None = None
    min_combined_score: int | None = None
