"""Company data payload types. Bottom layer, beside `types.py`."""

from pydantic import BaseModel

Number = int | float


class OptionContract(BaseModel):
    contract_symbol: str
    strike: Number
    last: Number | None
    bid: Number | None
    ask: Number | None
    volume: int | None
    open_interest: int | None
    implied_volatility_percent: Number | None
    in_the_money: bool | None
    delta: float | None
    gamma: float | None
    theta: float | None
    vega: float | None


class GreeksInputs(BaseModel):
    underlying_price: Number | None
    risk_free_rate_percent: Number
    risk_free_rate_source: str
    dividend_yield_percent: Number
    years_to_expiry: float | None
    theta_unit: str = "price change per calendar day"
    vega_unit: str = "price change per percentage point of implied volatility"


class OptionsChain(BaseModel):
    symbol: str
    underlying_price: Number | None
    currency: str | None
    market_state: str | None
    expiration: str
    expirations: list[str]
    strikes_available: int
    calls: list[OptionContract]
    puts: list[OptionContract]
    greeks_note: str
    greeks_inputs: GreeksInputs
    notes: list[str]
    fetched_at: str


class EarningsEstimate(BaseModel):
    period: str
    eps_average: Number | None = None
    eps_low: Number | None = None
    eps_high: Number | None = None
    eps_year_ago: Number | None = None
    eps_growth_percent: Number | None = None
    eps_analysts: int | None = None
    revenue_average: Number | None = None
    revenue_low: Number | None = None
    revenue_high: Number | None = None
    revenue_year_ago: Number | None = None
    revenue_growth_percent: Number | None = None
    revenue_analysts: int | None = None


class EarningsResult(BaseModel):
    date: str
    eps_estimate: Number | None = None
    eps_reported: Number
    surprise_percent: Number | None = None


class EarningsReport(BaseModel):
    symbol: str
    next_report_date: str | None
    next_report_date_latest: str | None
    next_report_date_is_estimate: bool | None
    eps_currency: str | None
    eps_basis: str | None
    revenue_currency: str | None
    estimates: list[EarningsEstimate]
    past_results: list[EarningsResult]
    notes: list[str]
    fetched_at: str


class NewsArticle(BaseModel):
    title: str | None
    source: str | None
    published: str | None
    url: str | None
    summary: str | None


class CompanyNews(BaseModel):
    symbol: str
    news_source: str
    notice: str
    articles: list[NewsArticle]
    fetched_at: str


class FinancialStatement(BaseModel):
    symbol: str
    statement: str
    period: str
    currency: str | None
    periods: list[str]
    line_items: dict[str, list[Number | None]]
    line_items_available: int
    fetched_at: str


class InsiderTrade(BaseModel):
    date: str | None = None
    insider: str | None = None
    position: str | None = None
    description: str | None = None
    shares: Number | None = None
    value: Number | None = None
    ownership: str | None = None


class InsiderTrades(BaseModel):
    symbol: str
    trades_available: int
    trades: list[InsiderTrade]
    note: str
    fetched_at: str


class SecFiling(BaseModel):
    date: str | None = None
    type: str | None = None
    title: str | None = None
    url: str | None = None
    document_url: str | None = None


class SecFilings(BaseModel):
    symbol: str
    filings_available: int
    filings: list[SecFiling]
    note: str
    edgar_url: str
    fetched_at: str


class PriceTargets(BaseModel):
    current: Number | None = None
    low: Number | None = None
    mean: Number | None = None
    median: Number | None = None
    high: Number | None = None


class RecommendationCounts(BaseModel):
    months_ago: int
    strong_buy: int | None
    buy: int | None
    hold: int | None
    sell: int | None
    strong_sell: int | None


class AnalystRatings(BaseModel):
    symbol: str
    currency: str | None
    price_targets: PriceTargets | None
    recommendations: list[RecommendationCounts]
    fetched_at: str
