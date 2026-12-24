# Tech debt tracker

One line per item. Remove the line in the same change that removes the debt.

| Item | Where | Phase to fix |
| --- | --- | --- |
| Multiprocess portfolio regression intermittently misses its 15-second readiness deadline; diagnostic reproductions remained in MCP/Pydantic imports, while the original test discards queued initialization errors on barrier failure. Underlying import slowness remains unproven; see `docs/testing/mcp-e2e-2026-10-04.md` | `tests/portfolio/test_service_concurrency.py` | test robustness |
| Daily-history validation has calendars for US stocks and `.L`, `.T`, `.TO`, `.AX`, `.HK`, `.DE` only; other exchange suffixes need verified mappings before history and dependent tools can accept them | `maverick/market_data/service.py` | market data |
| MCP Apps chart rendering | `maverick/` | deferred |
| Tasks extension for long-running backtests | `maverick/backtesting/` | deferred |
| Macro (FRED) port deferred; zero live consumers today; no macro domain exists yet | not ported | macro port |
| screening change-history (legacy pipeline) not ported; revisit if wanted | `maverick/screening/` | deferred |
| `MarketDataService._trading_days` rebuilds the exchange schedule for every history call, about 0.06 s each and two per refreshed symbol; this is most of a 200-symbol screen run (27 s measured on 2026-12-24, 12 s with the schedule memoized in a trial) | `maverick/market_data/service.py` | market data |
| `market_data_get_stock_fundamentals` carries no dividend fields (yield, rate, payout ratio) although yfinance's `info` has them, so a dividend question cannot be answered from Maverick (eval c17) | `maverick/market_data/` | market data |
| Stopping the server while Finviz is blocking requests can take up to a minute: a timed-out movers lookup leaves its thread in finvizfinance's retry loop, and shutdown waits for that thread | `maverick/market_data/fetchers.py` | market data |
