# Tech debt tracker

One line per item. Remove the line in the same change that removes the debt.

| Item | Where | Phase to fix |
| --- | --- | --- |
| Multiprocess portfolio regression intermittently misses its 15-second readiness deadline; diagnostic reproductions remained in MCP/Pydantic imports, while the original test discards queued initialization errors on barrier failure. Underlying import slowness remains unproven; see `docs/testing/mcp-e2e-2026-10-04.md` | `tests/portfolio/test_service_concurrency.py` | test robustness |
| Daily-history validation has calendars for US stocks and `.L`, `.T`, `.TO`, `.AX`, `.HK`, `.DE` only; other exchange suffixes need verified mappings before history and dependent tools can accept them | `maverick/market_data/calendars.py` | market data |
| MCP Apps chart rendering | `maverick/` | deferred |
| Tasks extension for long-running backtests | `maverick/backtesting/` | deferred |
| Macro (FRED) port deferred; zero live consumers today; no macro domain exists yet | not ported | macro port |
| screening change-history (legacy pipeline) not ported; revisit if wanted | `maverick/screening/` | deferred |
| Stopping the server while Finviz is blocking requests can take up to a minute: a timed-out movers lookup leaves its thread in finvizfinance's retry loop, and shutdown waits for that thread | `maverick/market_data/fetchers.py` | market data |
| With `--host 0.0.0.0`, which the Docker image uses, the HTTP server accepts any `Host` header, so a web page could reach it through DNS rebinding; the default Compose file publishes it on `127.0.0.1` only | `maverick/server/app.py` | server |
| Symbols without a supported calendar, such as `BTC-USD`, `EURUSD=X`, and `^FTSE`, are not rejected: a short date range returns rows and a longer one can fail with "Incomplete price history refresh" | `maverick/market_data/calendars.py`, `service.py` | market data |
| `PF_DEFAULT_PORTFOLIO_NAME` changes only the `portfolio://my-holdings` resource; every tool still defaults to `My Portfolio`, so with the variable set the resource and the tools read different portfolios | `maverick/portfolio/tools.py`, `tools_import.py`, `tools_risk.py` | portfolio |
| Source credibility does not reach the sentiment weights or the confidence score of a research report: a fixed 0.5 is used there, and using the real one changes the confidence of every report | `maverick/research/agents/synthesis.py` | research |
| The `regime_aware` strategy rarely trades, because its moving averages restart at each regime switch; the tool description says so | `maverick/backtesting/strategies/ml/regime_aware.py` | backtesting |
| A backtest that passes its time limit keeps one worker thread busy until it ends, which can also delay shutdown; Python cannot stop a thread | `maverick/backtesting/service_support.py` | backtesting |
