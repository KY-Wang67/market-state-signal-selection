# Reproduction Code

Weekly stock selection in the CSI 300 and S&P 500.

## Run

Use Python 3.10 and supply the tables described in [DATA_STRUCTURE.md](DATA_STRUCTURE.md).
Market and factor data are excluded.

```bash
python -m pip install -r requirements.txt
python run_reproduction.py --market all --check-data
python run_reproduction.py --market all
```

Use `a_share` or `us_stock` for one market. The data check reports file availability.
Use `--overwrite` to replace generated files in an existing output directory.

## Method

1. `hmm.py` standardizes six daily variables using training means and standard deviations.
   A two-state Gaussian HMM with full covariance retains the highest training likelihood
   among converged fits from seeds 0–49. The training Viterbi state with higher mean
   downside volatility is labeled high risk. The forward filter continues across segments.
2. `signals.py` selects five signals per state or globally. Training determines direction.
   The score averages training and validation Rank IC after direction adjustment.
   Validation IC must be positive. The absolute training IC correlation cap is 0.85.
   Training and validation labels must end within their respective segments.
3. `ranking.py` gates signal ranks by filtered probabilities and adds five common controls.
   Each window fits a pairwise XGBoost ranker on training weeks for State K5, Global K5
   and Full 101. The latter two use the same signal list in both states.
4. `portfolio.py` tracks buffered 24-stock portfolios, two constituent benchmarks
   and the local total-return index. One-way fees are 10 bp in China and 5 bp in the US.
5. `risk_adjustment.py` runs optional FF3, CH3 or FF5 regressions when paths are supplied.

Rolling windows, seeds and market parameters are in `config.json`.
The ranker adds 10,000 per window (starting at one) and offsets of 100, 200
and 400 for State, Global and Full 101 to the base seed.

## Results

Each market writes to `outputs/<market>/`. The main files are `hmm_probabilities.parquet`,
`selected_signals.csv`, `weekly_rank_ic.csv`, `stock_scores.parquet`, `target_holdings.parquet`,
`portfolio_returns.csv` and `performance_summary.csv`. Weekly Rank IC measures selected
signals before ranking. Returns and costs are decimal fractions.
