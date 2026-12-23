# Data Structure

The repository contains no market data, factor data, credentials, or download
scripts. Users supply their own authorized datasets. Paths are configured in
`config.json`.

The CSI 300 and S&P 500 use the same four required filenames and the same
column definitions:

```text
data/
├── a_share/
│   ├── daily_panel.parquet
│   ├── weekly_panel.parquet
│   ├── market_observations.parquet
│   └── benchmark_total_return.parquet
└── us_stock/
    ├── daily_panel.parquet
    ├── weekly_panel.parquet
    ├── market_observations.parquet
    └── benchmark_total_return.parquet
```

These directories and files are user-created and are ignored by Git.

## 1. Daily stock panel

File: `daily_panel.parquet`

Unique key: `(date, symbol)`

Required columns:

| Column | Definition |
| ---------------------- | ------------------------------------------------------------------ |
| `date` | Trading date. |
| `symbol` | Stable security identifier stored as text. |
| `raw_close` | Unadjusted closing price. |
| `volume` | Trading volume. |
| `adj_close` | Adjusted closing price used for return and predictor construction. |
| `amount` | Daily trading value. |
| `float_market_value` | Float market capitalization. |

`amount` and `float_market_value` must use a common monetary scale within each
market. The code uses ratios, so the scale may differ between markets but may
not vary within a market.

The panel should start sufficiently early to provide the required lookback history, including 120 trading days before the first evaluated signal date.

## 2. Weekly signal panel

File: `weekly_panel.parquet`

Unique key: `(signal_date, symbol)`

Required columns:

| Column | Definition |
| ------------------------------------- | ----------------------------------------------------------------------------------------- |
| `signal_date` | Date on which signals are observed after the close. |
| `execution_date` | Next trading-day close used for execution. |
| `next_execution_date` | End of the holding interval and next rebalance date. |
| `symbol` | Security identifier matching the daily panel. |
| `is_member` | Point-in-time membership on the signal date. |
| `forward_return` | Ranking label from the adjusted close on `execution_date` to that on `next_execution_date`. |
| `alpha101_001` ... `alpha101_101` | Alpha101 signals known at the signal close. |

The realized portfolio return must include distributions, corporate actions and
delisting or terminal returns where applicable in both markets. Missing ranking
labels are excluded from model fitting.

By default, the portfolio uses `forward_return`. If realized returns differ, supply
`holding_return` for all intervals. For US stocks, compound daily total returns
over `(execution_date, next_execution_date]` including delisting returns. Set the optional `terminal` flag to 1
when proceeds become cash at the end of an interval. Provide a complete realized
return for every terminal event. For identifier changes, include the conversion
in the holding return and supply the mapping below.

Execution requires positive finite raw and adjusted prices and volume.
Include daily quotes through the last execution date. Blocked purchases stay in
cash. Frozen positions use the last available adjusted price when a return is missing.

The weekly panel contains the execution schedule, so neither market requires
a separate trading-calendar or weekly-schedule file.

## 3. Market observations

File: `market_observations.parquet`

Unique key: `date`

Required columns:

| Column | Definition |
| ---------------------------- | -------------------------------------------------------------- |
| `date` | Trading date. |
| `drawdown_20` | Index close divided by its 20-day high, minus one. |
| `breadth_80` | Fraction of eligible constituents with positive 80-day returns. |
| `downside_20` | Sample standard deviation of 20 daily index returns with positive returns set to zero. |
| `size_turnover_gap_innovation_20_60` | Log median turnover of the largest size tercile minus that of the smallest. Subtract the preceding 60-day mean from the latest 20-day mean. |
| `corr_down_minus_up_60_shift_126` | Mean pairwise stock correlation on down days minus that on up days over 60 days. Subtract the prior 126-day median, divide by the prior interquartile range and clip to [−5, 5]. |
| `session_overnight_downside_share_60` | Sum of squared negative overnight log returns over 60 days divided by the combined sums for overnight and intraday losses. |

Supply complete daily observations from the first training day through the last test day.
Compute rolling inputs using earlier history. The index and its constituents refer to the local market.

## 4. Official total-return benchmark

File: `benchmark_total_return.parquet`

Unique key: `date`

Required columns:

| Column | Definition |
| ---------------------- | ---------------------------------- |
| `date` | Trading date. |
| `total_return_index` | Official total-return index level. |

Use the CSI 300 total-return index for the A-share application and the S&P 500
total-return index for the US application.

## Optional corporate-action table

Corporate actions are optional because `adj_close` and `forward_return`
already incorporate economic return effects. A separate table is needed only
when identifiers change across holding periods.

Configured default filename: `corporate_actions.csv`

Required columns when supplied:

| Column | Definition |
| ---------------------- | --------------------------------- |
| `effective_date` | First date of the new identifier. |
| `source_symbol` | Identifier before the event. |
| `destination_symbol` | Identifier after the event. |

For share conversions, supply `share_ratio` (destination shares per source share).
If a suspended stock leaves the weekly panel before conversion, this ratio and
the daily prices determine the return until the next execution date.
The same structure applies to both markets.

## Optional risk-factor data

A user may store an authorized CSV or Parquet file anywhere and place its path in `config.json`. All factor
returns must be decimal simple returns, not percentages.

A-share FF3 fields:

```text
date, rf, mkt_rf, smb, hml
```

A-share CH3 fields:

```text
date, rf, mkt_rf, smb, vmg
```

US FF5 fields:

```text
date, rf, mkt_rf, smb, hml, rmw, cma
```

The code aggregates daily factors over the exact open-closed interval
`(execution_date, next_execution_date]`.

## General requirements

- Dates must be parseable by pandas and use one consistent timezone convention.
- Returns must be decimal simple returns.
- Each declared key must be unique.
- Membership must be historical and point-in-time.
- Signals and control variables may use only information available at the
  signal-date close.
- The two markets may have different symbols and currencies, but their table
  structures remain the same.
