# Quality score

Assessment after the October 4, 2026 correctness implementation and independent
review. Grades are judgments within the reviewed scope, not coverage percentages
or a guarantee of financial accuracy. A means the accepted offline contracts have
no remaining actionable finding; B means a product, provider, or delivery gate
remains. Earlier C/D grades documented reproduced defects before these fixes.

The [completed plan](exec-plans/completed/2026-10-04-correctness-and-reliability.md)
records commits and verification. The original [review](design-docs/2026-10-04-project-review.md)
remains historical evidence of the reproduced failures.

| Area | Grade | Current evidence and remaining limit |
| --- | --- | --- |
| `maverick/platform/` | A | Redis expiry, status-based breaker failures, and memory SQLite lifetime/cancellation have regressions; all 14 import contracts hold. |
| `maverick/market_data/` | B | SQLite/PostgreSQL upserts, snapshot generations, partial-response preservation, and additive migration verified. Exchange holidays and local dates are tested for the supported suffixes. Additional calendars, provider accuracy, 24-hour refresh latency, and leading-gap ambiguity remain limits. |
| `maverick/technical/` | A | Golden indicator tests and requested-window observed levels pass; synthetic percentage levels removed. |
| `maverick/screening/` | B | Layering, rubric behavior, and the combined/local universe tested, including the `auto_loaded` mark on SQLite and PostgreSQL. The large-cap list depends on Yahoo's screener being available. |
| `maverick/portfolio/` | A | Concurrent writes, journal precision/validation, ATR units, correlation diagonals, and watchlist discovery verified. Existing documented storage precision limits still apply. |
| `maverick/backtesting/` | B | Causal features/weights, 252-session metrics, nullable profit factors, durations, and bounded MCP responses verified. Strategy effectiveness and live execution behavior are not evaluated. |
| `maverick/research/` | B | Citations/routing/evidence errors and actual SDK request serialization tested offline. Live provider availability and answer quality are unverified. |
| `maverick/server/` | A | Assembly exposes 49 core or 64 full tools; real core-only installed-wheel smoke passes outside the checkout. |
| Packaging and delivery | B | Direct wheel and sdist exclusions, extracted-source checks, and container persistence verified. CI lanes added. The release publishes to PyPI, GHCR, and the MCP Registry, and the built package was run on Python 3.12, 3.13, and 3.14. |
