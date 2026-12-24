# Portfolio Feature

The portfolio feature persists personal holdings locally and lets analysis tools
use that context when the user asks about "my holdings" or an owned ticker.

This is educational tooling only. It is not investment, tax, or trading advice.

## Capabilities

- Add, remove, view, and clear local portfolio positions.
- Import positions from a broker's CSV export, with a preview before saving.
- Store one default personal portfolio named `My Portfolio`.
- Track shares, average cost basis, total cost, purchase date, and optional
  notes.
- Calculate live current value and unrealized P&L when current prices are
  available.
- Expose holdings through the `portfolio://my-holdings` MCP resource.
- Let portfolio-aware tools auto-fill owned tickers for comparison,
  correlation, and risk analysis.

## MCP Surfaces

`maverick/portfolio/tools.py` (positions), `tools_import.py` (CSV import),
`tools_risk.py` (risk, sizing, and comparison), `tools_watchlist.py`
(watchlists), and `tools_journal.py` (trade journal) hold 25 `portfolio_*`
tools total, including:

- `portfolio_add_position`
- `portfolio_import_positions`
- `portfolio_get_my_portfolio`
- `portfolio_remove_position`
- `portfolio_clear_portfolio`
- `portfolio_compare_tickers`
- `portfolio_correlation_analysis`
- `portfolio_risk_adjusted_analysis`

The risk dashboard (`portfolio_get_risk_dashboard`,
`portfolio_check_position_risk`, `portfolio_get_regime_adjusted_sizing`,
`portfolio_get_risk_alerts`), watchlist (`portfolio_watchlist_*`), and trade
journal (`portfolio_journal_*`, `portfolio_get_strategy_performance`) tools
also live in this domain; see `ARCHITECTURE.md` for the full tool
count.

## Importing a Broker CSV

`portfolio_import_positions` takes the text of a CSV file, never a path or a
URL, so the server does not read files from disk. The limits are 1,000,000
characters and 5,000 lines.

1. The first call, with `confirm=False`, saves nothing. It returns the columns
   it used, the positions it would add, the tickers already held, and every
   skipped row with its line number and reason.
2. The same call with `confirm=True` saves all of the new positions in one
   transaction. If anything fails, none are saved.

Rules:

- A ticker already in the portfolio is left unchanged and listed in
  `already_held`. This is checked again under the write lock, so importing a
  file twice, or two imports at once, cannot add a holding twice. To add
  shares to a held ticker, use `portfolio_add_position`.
- Rows for the same ticker (tax lots, or several accounts in one file) become
  one position. Their exact costs are added up and rounded once.
- The cost per share is used when the file has one. If the row also has a total
  that differs by more than 1 percent, the row is skipped, unless the
  difference is only the rounding of a low per-share cost, in which case the
  total is used. If only a total is given, it is divided by the shares.
  Brokers round the cost per share, so a saved total can differ slightly from
  the total in the file.
- A market price is never used as a cost. A plain `price` column counts as the
  price paid only when the file has no market value or other broker columns,
  and the result then has a warning that says so.
- Cash, money market funds, options, bonds, short positions, rows not in US
  dollars, totals, notes, and rows without a usable cost are skipped.
- A ticker with some rows imported and others skipped has a warning, because
  its position may not hold every share in the file.
- Tax lots are left out when the same account has a summary row for the ticker
  that was read, because they repeat its shares.
- A row with broken quotation marks is skipped.
- The purchase date is the day of the import. A position has one date, and
  most broker files have none.
- Sector lookups run before the transaction, four at a time, for at most 30
  seconds in total. A failed lookup never blocks the import.

### Files It Reads

These column names come from public descriptions and public sample files. **None
of them has been tested against a real export from a broker account.** Brokers
also change these files. Check the preview against your statement before you
confirm it.

| File | Columns used | Based on |
| --- | --- | --- |
| Schwab positions | `Symbol`, `Qty (Quantity)` or `Quantity`, `Cost Basis` (a total), `Security Type` or `Asset Type` | [opensteuerauszug format notes](https://github.com/vroonhof/opensteuerauszug/blob/main/src/opensteuerauszug/importers/schwab/formats.md), [beancount_reds_importers](https://github.com/redstreet/beancount_reds_importers) |
| Fidelity positions | `Symbol`, `Quantity`, `Average Cost Basis`, `Cost Basis Total` (also in the newer sentence case) | [beancount_reds_importers](https://github.com/redstreet/beancount_reds_importers), [financial-variables sample](https://github.com/multifol-io/financial-variables) |
| Vanguard cost basis page, unrealized gains export | `Symbol/CUSIP`, `Quantity`, `Cost per share`, `Total cost` | [a 2021 Bogleheads forum post](https://www.bogleheads.org/forum/viewtopic.php?t=358177) |
| Interactive Brokers activity statement (English) | The `Open Positions` section: `Symbol`, `Quantity`, `Cost Price`, `Cost Basis`, `Asset Category`, `Currency` | [IBKR statement guide](https://ibkrguides.com/reportingreference/reportguide/openpositions_default.htm), public sample statements |
| Interactive Brokers Flex Query, open positions | `Symbol`, `Quantity`, `CostBasisPrice`, `CostBasisMoney`, `AssetClass`, `CurrencyPrimary`, `Side`, `LevelOfDetail` | [IBKR Flex Query reference](https://ibkrguides.com/reportingreference/reportguide/open%20positionsfq.htm) |
| Any other CSV | A ticker (`symbol`, `ticker`), a share count (`shares`, `quantity`, `qty`), and a cost (`cost per share`, `average cost`, `purchase price`, `total cost`, `cost basis`, or `price` as above) | |

Vanguard's holdings download (`Account Number, Investment Name, Symbol, Shares,
Share Price, Total Value`) has no cost at all. The import refuses it and points
to the cost basis page.

Fidelity prints some class shares without a separator. `BRKA`, `BRKB`, `BFA`,
and `BFB` are read as `BRK.A`, `BRK.B`, `BF.A`, and `BF.B`. Other class shares
written that way are not recognized and keep the ticker in the file. If you
already hold one of these four without the dot, the import treats it as held,
does not add it again, and warns you. `portfolio_add_position` and
`portfolio_remove_position` match the exact ticker, so keep using the spelling
your portfolio has (`BRKB`) for that holding.

## Cost Basis Method

MaverickMCP uses the average cost method:

```text
Average cost basis = total cost of all shares / total number of shares
```

When adding shares to an existing position:

```python
new_total_shares = existing_shares + new_shares
new_total_cost = existing_total_cost + (new_shares * purchase_price)
new_average_cost = new_total_cost / new_total_shares
```

When selling part of a position, the remaining position keeps the same average
cost basis:

```python
new_shares = existing_shares - sold_shares
new_total_cost = new_shares * average_cost_basis
```

When all shares are removed, the position row is removed.

## Sector Tagging

`portfolio_add_position` and `portfolio_import_positions` best-effort populate
each position's GICS sector from yfinance fundamentals. Provider failures
store `NULL` and never block the position write; existing databases gain the nullable sector column
automatically at startup.

Positions without a sector surface as `Unknown`. Portfolio snapshots expose
`sector_exposure` as the fraction of portfolio value in each sector. The risk
dashboard keeps the `Unknown` concentration bucket visible, but that bucket
never produces a sector-concentration alert.

The risk dashboard, the risk alerts, and the position check count a holding at
its average cost when its price cannot be fetched. Each of them lists those
tickers in `valued_at_cost`, which is empty when every price was fetched.

## Precision Rules

- Use `Decimal` for financial calculations.
- Shares support fractional quantities.
- Persist shares rounded half-up to 8 decimal places.
- Persist average cost basis and total cost rounded half-up to 4 decimal
  places.
- Round only at storage or display boundaries.
- Do not use float math for cost-basis calculations.

## Validation Rules

- Tickers are normalized to uppercase. A class share can be written `BRK.B`,
  `BRK/B`, `BRK B`, or `BRK-B`, and is stored as `BRK.B`. The endings `L`, `F`,
  `V`, and `T` are rejected because they mark foreign exchanges (`VOD.L`).
- Shares added or removed must be positive.
- Purchase price must be positive.
- Removing more shares than owned closes the position.
- A sale amount is rounded to 8 places before it is subtracted. A sale whose
  remaining shares round to 0 at 8 places, or whose remaining total cost
  rounds to 0 at 4 places, closes the position.
- A purchase is rejected as too small when its total cost rounds to 0 at 4
  places (or its share count or average cost basis rounds to 0), for example
  0.001 shares at 0.01. A purchase added to an existing position is also
  rejected when its own share count rounds to 0 at 8 places, because it would
  change the cost without adding shares.
- A sale amount that rounds to 0 at 8 places is rejected rather than treated
  as a sale of nothing.
- Current price may be unavailable; in that case portfolio display should
  degrade without inventing market values.

## P&L Calculation

```text
Current value = shares * current price
Unrealized P&L = current value - total cost
P&L percentage = unrealized P&L / total cost * 100
```

If total cost is zero, return a safe zero percentage rather than dividing by
zero. A zero-cost position should not normally exist because validation rejects
zero or negative purchase prices.

## Position-Aware Analysis

Portfolio-aware tools should still work with explicit tickers. When no explicit
tickers are supplied and the portfolio has holdings, they can use the portfolio
tickers automatically. Responses should clearly indicate when portfolio context
was used.

## Storage

Positions are stored in the `pf_portfolios` and `pf_positions` tables
(SQLAlchemy Core, `maverick/portfolio/data.py`). The active personal-use
default is a single local portfolio, not a hosted multi-user product.

The ledger rounds shares to 8 decimal places and average cost basis and
total cost to 4, half-up, the same scales the columns declare. SQLite and
Postgres therefore both store exactly what the ledger computed. SQLite stores
floats, so its exactness holds up to 15 significant digits: shares below
10,000,000 and costs below 100,000,000,000.

## Concurrent position changes

Adding shares, importing a CSV, removing shares, and clearing a portfolio each
run in a single serialized transaction. SQLite reserves its database write lock before reading
positions. PostgreSQL locks the parent portfolio row. Service instances and
processes using the same database therefore preserve acknowledged changes.
The sector lookup happens before the transaction, so a network request does
not hold a database lock. Failed transactions roll back.

When a portfolio name has no positions, `portfolio_get_my_portfolio` also returns
`saved_portfolios`, the names of that user's portfolios that do have positions.
Names match exactly, so this shows a wrong one. Empty portfolios are left out,
because an older version saved a row for any name it was asked to clear.

Reading or clearing a missing portfolio does not create a portfolio row. A cancelled call
can still commit if its database worker has already started. Read the current
holdings before retrying a cancelled mutation because its outcome may be
unknown to the caller.

## Trade journal validation and precision

Journal sides accept `long` or `short`, without regard to letter case. Entry
prices, exit prices, and share quantities must be finite and greater than zero.
Invalid service calls raise `ValueError`; MCP tools return an error without
changing the trade. A closed trade cannot be closed again. In the add, close,
update, delete, and review tool results, `status` is the call's result
(`success` or `error`) and `trade_status` is the trade's own `open` or `closed`
state.

A journal symbol is trimmed and stored in upper case, and a blank one is
rejected. The same rule applies to watchlist symbols. Neither is changed in any
other way, so `BRK.B` and `BRK-B` are different symbols in both. Rows that an
older version saved with whitespace around the symbol are still found.

Unit prices keep sub-cent precision within the existing Float storage limits.
The service calculates profit or loss with `Decimal` and rounds the final
amount to cents using half-up rounding. For example, 10,000 long shares entered
at $0.0041 and closed at $0.0051 produce $10.00 of profit. Existing journal rows
and column types are not rewritten.

Exit dates cannot precede entry dates. Date-only and naive timestamps mean UTC,
and explicit offsets are converted to UTC before storage. Historical SQLite
rows without timezone information are interpreted as UTC because their original
offsets cannot be recovered.

A strategy tag without losing trades has a null `profit_factor`, because there
is no loss to divide by. The `strategy_performance` table does not allow NULL in
that column, so it stores 0 there, and infinity in rows from older versions.
Every read returns null when `loss_count` is 0, so no migration is needed.
`portfolio_get_strategy_performance` with `compare` ranks by expectancy, so a
null does not affect the order.

## Correcting and deleting trades

`portfolio_journal_update_trade` changes only the fields it is given, with the
same checks as adding and closing. An empty text clears the rationale or notes,
and an empty list clears the tags. It cannot close or reopen a trade: an exit
price or date for an open trade returns an error.

`portfolio_journal_delete_trade` deletes one trade and returns it.

`strategy_performance` stores a summary for each tag. Updating or deleting a
closed trade recalculates its profit, and the summary of every tag it had or
now has, in one transaction. If any part fails, nothing changes. A tag with no
closed trades left has no row and reads as not found. Closing a trade saves the
trade first and the summaries after it, as before.

Changes to closed trades and summaries run one at a time: SQLite reserves the
writer before the first read, and PostgreSQL locks `journal_entries` against
other writers until the transaction ends. Reads are not blocked.

SQLite can give a new trade or watchlist the ID of a deleted one. PostgreSQL
does not reuse IDs.


## ATR position sizing and correlation

The ATR sizing tool uses a cash-risk budget of `account × 1% × risk_level/100`.
It divides that budget by the returned entry-to-stop distance, rounds down to
whole shares, and caps the position at available account cash. Position value
is shares times entry price; `max_risk_amount` is shares times stop distance.
Reward/risk is the target-to-entry distance divided by the entry-to-stop distance.
These calculations use Decimal until response serialization.

For an account of 100,000, price of 100, ATR of 2, and risk level 50, the tool
returns a stop of 97, target of 103, 166 shares, position value of 16,600,
maximum price-distance risk of 498, and reward/risk of 1.0. Doubling ATR halves
the whole-share limit to 83. Risk level zero sizes zero shares. Invalid or
nonpositive prices, ATR, account values, or stops return an error.

`confidence_score` is null, with an explanation that this is a sizing heuristic,
not a calibrated probability. It does not estimate execution gaps or slippage.
Unit prices retain sub-cent precision; cash amounts are displayed to cents.

`portfolio_get_regime_adjusted_sizing` reads the market regime from SPY prices.
When they cannot be fetched, or there are fewer than 51 daily closes, it returns
an error that says the regime could not be determined. It never falls back to a
full-size position. The SPY prices it loads do not add SPY to the symbols that
screens run on by default.

Correlation excludes matrix diagonals by position, so a correlation of exactly
1.0 between two distinct symbols remains in the average. Constant prices or
other undefined correlations produce an error instead of a diversification score.


## Watchlist discovery

`portfolio_watchlist_list` is read-only and returns `watchlists`, ordered by
creation ID, with each list's ID, name, and description, plus the total count. It performs
no quote lookup. Use an existing ID for additions, removals, and briefings.
An empty database returns an empty list.

`portfolio_watchlist_brief` returns success with no items for an existing empty
watchlist. An unknown ID returns an error before fetching quotes, so a client
can distinguish a missing list from an empty one.

`portfolio_watchlist_delete` deletes a list and its items in one transaction and
returns the name and the number of items removed. A symbol added twice counts
twice. An unknown ID returns an error.

A watchlist name must not be blank. Symbols follow the same rule as journal
symbols: trimmed, stored in upper case, and rejected when blank.
