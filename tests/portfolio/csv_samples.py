"""Synthetic broker exports for the CSV import tests.

The header rows match public descriptions of each broker's file (the sources
are listed in `docs/features/portfolio.md`). Every account and holding below
is invented. None of these has been checked against a real export.
"""


def _row(*cells: str) -> str:
    return ",".join(f'"{cell}"' for cell in cells)


_BLANK_17 = _row(*[""] * 17)
_SCHWAB_HEADER = _row(
    "Symbol",
    "Description",
    "Qty (Quantity)",
    "Price",
    "Price Chng $ (Price Change $)",
    "Price Chng % (Price Change %)",
    "Mkt Val (Market Value)",
    "Day Chng $ (Day Change $)",
    "Day Chng % (Day Change %)",
    "Cost Basis",
    "Gain $ (Gain/Loss $)",
    "Gain % (Gain/Loss %)",
    "Ratings",
    "Reinvest?",
    "Reinvest Capital Gains?",
    "% of Acct (% of Account)",
    "Security Type",
)


def _schwab(symbol: str, name: str, shares: str, cost: str, kind: str) -> str:
    return _row(
        *(symbol, name, shares, "$999.99", "$1.00", "0.1%", "$9,999.90"),
        *("$1.00", "0.1%", cost, "$1.00", "0.1%", "--", "No", "N/A", "5%", kind),
    )


SCHWAB = "\r\n".join(
    [
        _row("Positions for All-Accounts as of 04:00 PM ET, 2026/12/01", *[""] * 16),
        _BLANK_17,
        _row("Individual ...111", *[""] * 16),
        _SCHWAB_HEADER,
        _schwab("MSFT", "MICROSOFT CORP", "12", "$3,600.00", "Equity"),
        _schwab("BRK/B", "BERKSHIRE HATHAWAY CLASS B", "5", "$1,750.00", "Equity"),
        _schwab(
            "SCHB", "SCHWAB ETF", "1,000.5", "$20,010.00", "ETFs & Closed End Funds"
        ),
        _schwab("SWPPX", "SCHWAB S&P 500", "50.123", "Incomplete", "Mutual Fund"),
        _schwab("AAPL 01/15/2027 230.00 C", "CALL APPLE", "1", "$310.00", "Option"),
        _schwab("91282CJL6", "US TREASURY NOTE", "2,000", "$1,990.00", "Fixed Income"),
        _schwab("Cash & Cash Investments", "--", "--", "--", "Cash and Money Market"),
        _schwab("Account Total", "--", "--", "$27,660.00", "--"),
        _BLANK_17,
        _row("Roth IRA ...222", *[""] * 16),
        _SCHWAB_HEADER,
        _schwab("MSFT", "MICROSOFT CORP", "8", "$1,000.00", "Equity"),
        _schwab("Account Total", "--", "--", "$1,000.00", "--"),
        "",
    ]
)

FIDELITY_TITLE_CASE_HEADER = (
    "Account Number,Account Name,Symbol,Description,Quantity,Last Price,"
    "Last Price Change,Current Value,Today's Gain/Loss Dollar,"
    "Today's Gain/Loss Percent,Total Gain/Loss Dollar,Total Gain/Loss Percent,"
    "Percent Of Account,Cost Basis Total,Average Cost Basis,Type"
)
FIDELITY_SENTENCE_CASE_HEADER = (
    "Account number,Account name,Symbol,Description,Quantity,Last price,"
    "Last price change,Current value,Today's gain/loss dollar,"
    "Today's gain/loss percent,Total gain/loss dollar,Total gain/loss percent,"
    "Percent of account,Cost basis total,Average cost basis,Type"
)
# Fidelity ends each row with a comma that its header row does not have.
_FIDELITY_ROWS = """\
X1,Individual,SPAXX**,HELD IN MONEY MARKET,,,,$1520.33,,,,,6.04%,,,Cash,
X1,Individual,AAPL,APPLE INC,25,$227.52,+$1.14,$5688.00,+$28.50,+0.50%,+$1938.00,+51.68%,22.60%,$3750.00,$150.00,Cash,
X1,Individual,BRKB,BERKSHIRE HATHAWAY CLASS B,2,$500.00,-$1.00,$1000.00,-$2.00,-0.20%,+$200.00,+25%,5.00%,$800.00,$400.00,Margin,
X1,Individual, -F270115C10,F JAN 15 2027 $10 CALL,1,$3.10,-$0.20,$310.00,+$20.00,+6.06%,-$95.00,-23.46%,1.23%,$405.00,$4.05,Margin,
X1,Individual,TSLA,TESLA INC,-3,$300.00,$0.00,-$900.00,$0.00,0.00%,$0.00,0.00%,-3.00%,$900.00,$300.00,Margin,
X1,Individual,912797LB1,UNITED STATES TREAS BILLS,5000,$99.512,$0.00,$4975.60,$0.00,0.00%,+$25.60,+0.52%,19.77%,$4950.00,$99.00,Cash,
X1,Individual,Pending Activity,,,,,$-250.00,,,,,,,,,
X2,ROTH IRA,AAPL,APPLE INC,10,$227.52,+$1.14,$2275.20,+$11.40,+0.50%,+$475.20,+26.40%,48.18%,$1800.00,$180.00,Cash,
X2,ROTH IRA,FXAIX,FIDELITY 500 INDEX FUND,12.345,$198.20,-$0.66,$2446.78,-$8.15,-0.33%,n/a,n/a,51.82%,n/a,n/a,Cash,

"The figures in this file are invented, and this line stands in for a disclaimer."

"Date downloaded Dec-01-2026 at 10:42 a.m ET"
"""


def fidelity(header: str) -> str:
    return "\ufeff" + header + "\n" + _FIDELITY_ROWS


VANGUARD_HOLDINGS = """\
Account Number,Investment Name,Symbol,Shares,Share Price,Total Value,
10000001,VANGUARD TOTAL STOCK MARKET ETF,VTI,30.000,285.10,8553.00,
10000001,VANGUARD FEDERAL MONEY MARKET FUND,VMFXX,1250.400,1.00,1250.40,



Account Number,Trade Date,Settlement Date,Transaction Type,Transaction Description,Investment Name,Symbol,Shares,Share Price,Principal Amount,Commission Fees,Net Amount,Accrued Interest,Account Type,
10000001,01/10/2026,01/13/2026,Buy,Buy,VANGUARD TOTAL STOCK MARKET ETF,VTI,5.0,283.00,-1415.00,0.0,-1415.00,0.0,CASH,
"""

# The cost basis page's "unrealized" export: one row per tax lot.
VANGUARD_COST_BASIS = """\
Account,Symbol/CUSIP,Description,Acquired date,Cost basis method,Quantity,Cost per share,Total cost,Market value as of 12/01/2026 4:00 PM EDT,Short term gain loss as of 12/01/2026 4:00 PM EDT,Long term gain loss as of 12/01/2026 4:00 PM EDT,Total gain loss as of 12/01/2026 4:00 PM EDT,Covered/Non-covered,Percent gain loss
10000001,VTI,VANGUARD TOTAL STOCK MARKET ETF,01/10/2024,SpecID,10.0000,$200.00,"$2,000.00","$2,851.00",--,$851.00,$851.00,Covered,42.55%
10000001,VTI,VANGUARD TOTAL STOCK MARKET ETF,01/10/2025,SpecID,5.0000,$230.00,"$1,150.00","$1,425.50",$275.50,--,$275.50,Covered,23.96%
"""

IBKR_ACTIVITY = """\
Statement,Header,Field Name,Field Value
Statement,Data,BrokerName,Interactive Brokers
Open Positions,Header,DataDiscriminator,Asset Category,Currency,Symbol,Quantity,Mult,Cost Price,Cost Basis,Close Price,Value,Unrealized P/L,Code
Open Positions,Data,Summary,Stocks,USD,AAPL,20,1,195.8,3916,250.42,5008.4,1092.4,
Open Positions,Data,Lot,Stocks,USD,AAPL,12,,190,2280,250.42,3005.04,725.04,LT
Open Positions,Data,Lot,Stocks,USD,AAPL,8,,204.5,1636,250.42,2003.36,367.36,ST
Open Positions,Data,Summary,Stocks,USD,BRK B,3,1,400.333333333,1201,500,1500,299,
Open Positions,Total,,Stocks,USD,,,,,5117,,6508.4,1391.4,
Open Positions,Data,Summary,Stocks,EUR,SAP,10,1,120,1200,130,1300,100,
Open Positions,Data,Summary,Equity and Index Options,USD,MSFT 15JAN27 400 C,1,100,2,200,1,100,-100,
Trades,Header,DataDiscriminator,Asset Category,Currency,Symbol,Date/Time,Quantity,T. Price,Proceeds
Trades,Data,Order,Stocks,USD,AAPL,"2026-01-03, 14:31:00",20,195.8,-3916
Notes,Header,Type,Note
Notes,Data,General,Invented data
"""

IBKR_FLEX = """\
"ClientAccountID","CurrencyPrimary","AssetClass","Symbol","Description","Multiplier","ReportDate","Quantity","MarkPrice","PositionValue","CostBasisPrice","CostBasisMoney","Side","LevelOfDetail"
"U1","USD","STK","VOO","VANGUARD S&P 500 ETF","1","20261201","9","538.1","4842.9","424.2","3817.8","Long","SUMMARY"
"U1","USD","STK","VOO","VANGUARD S&P 500 ETF","1","20261201","9","538.1","4842.9","424.2","3817.8","Long","LOT"
"U1","USD","STK","GME","GAMESTOP CORP","1","20261201","-5","25","-125","30","-150","Short","SUMMARY"
"U1","USD","OPT","SPY   270115P00500000","SPY 15JAN27 500 P","100","20261201","1","4","400","5","500","Long","SUMMARY"
"""

PLAIN = "symbol,shares,price\nAAPL,10,100\nMSFT,2.5,250.25\n"
