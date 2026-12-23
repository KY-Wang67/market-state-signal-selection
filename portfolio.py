"""Continuous weekly portfolios and proportional transaction costs."""

import numpy as np
import pandas as pd

from common import (
    inverse_volatility_weights, normalize_panel, require_columns, trailing_volatility,
)


def build_weight_schedule(
    targets: pd.DataFrame,
    weekly_panel: pd.DataFrame,
    daily_panel: pd.DataFrame,
    portfolio: dict,
) -> pd.DataFrame:
    """Build model and common benchmark target weights."""

    weekly = normalize_panel(weekly_panel)
    daily = normalize_panel(daily_panel)
    target_panel = normalize_panel(targets)
    require_columns(
        weekly,
        (
            "signal_date",
            "execution_date",
            "next_execution_date",
            "symbol",
            "forward_return",
            "is_member",
        ),
        "weekly_panel",
    )
    target_intervals = target_panel[
        ["signal_date", "execution_date", "next_execution_date"]
    ].drop_duplicates()
    signal_dates = target_intervals["signal_date"].drop_duplicates()
    volatility = trailing_volatility(
        daily,
        signal_dates,
        int(portfolio["volatility_lookback"]),
        int(portfolio["minimum_volatility_observations"]),
    )
    volatility_by_date = {
        date: frame[["symbol", "volatility"]]
        for date, frame in volatility.groupby("signal_date", sort=False)
    }
    cap = float(portfolio["maximum_stock_weight"])
    rows: list[dict] = []

    def append_group(
        strategy: str,
        signal_date: pd.Timestamp,
        execution_date: pd.Timestamp,
        next_execution_date: pd.Timestamp,
        weights: pd.Series,
        weighting_method: str,
    ) -> None:
        for symbol, weight in weights.items():
            rows.append(
                {
                    "strategy": strategy,
                    "weighting_method": weighting_method,
                    "signal_date": signal_date,
                    "execution_date": execution_date,
                    "next_execution_date": next_execution_date,
                    "symbol": str(symbol),
                    "target_weight": float(weight),
                }
            )

    for (strategy, signal_date), group in target_panel.groupby(
        ["strategy", "signal_date"], sort=True
    ):
        symbols = group["symbol"].drop_duplicates().tolist()
        vol = volatility_by_date.get(pd.Timestamp(signal_date), pd.DataFrame())
        weights = inverse_volatility_weights(symbols, vol, cap)
        append_group(
            str(strategy),
            pd.Timestamp(signal_date),
            pd.Timestamp(group["execution_date"].iloc[0]),
            pd.Timestamp(group["next_execution_date"].iloc[0]),
            weights,
            "inverse_volatility_60d",
        )

    eligible_weekly = weekly.loc[
        pd.to_numeric(weekly["is_member"], errors="coerce").eq(1)
    ].merge(
        target_intervals,
        on=["signal_date", "execution_date", "next_execution_date"],
        how="inner",
        validate="many_to_one",
    )
    for signal_date, group in eligible_weekly.groupby("signal_date", sort=True):
        symbols = group["symbol"].drop_duplicates().tolist()
        if not symbols:
            continue
        execution_date = pd.Timestamp(group["execution_date"].iloc[0])
        next_execution_date = pd.Timestamp(group["next_execution_date"].iloc[0])
        equal = pd.Series(1.0 / len(symbols), index=pd.Index(symbols, name="symbol"))
        append_group(
            "AllConstituentsEqualWeight",
            pd.Timestamp(signal_date),
            execution_date,
            next_execution_date,
            equal,
            "equal_weight",
        )
        vol = volatility_by_date.get(pd.Timestamp(signal_date), pd.DataFrame())
        inverse = inverse_volatility_weights(symbols, vol, cap)
        append_group(
            "AllConstituentsInverseVolatility",
            pd.Timestamp(signal_date),
            execution_date,
            next_execution_date,
            inverse,
            "inverse_volatility_60d",
        )
    return pd.DataFrame(rows)


def remap_weights_for_actions(
    weights: dict[str, float],
    actions: pd.DataFrame | None,
    previous_date: pd.Timestamp | None,
    execution_date: pd.Timestamp,
) -> dict[str, float]:
    """Carry weights across identifier changes recorded by the user."""

    if actions is None or actions.empty:
        return weights
    lower = pd.Timestamp.min if previous_date is None else pd.Timestamp(previous_date)
    active = actions.loc[
        actions["effective_date"].gt(lower)
        & actions["effective_date"].le(pd.Timestamp(execution_date))
    ]
    remapped = dict(weights)
    for row in active.sort_values("effective_date").itertuples(index=False):
        source, destination = str(row.source_symbol), str(row.destination_symbol)
        if source in remapped:
            remapped[destination] = remapped.get(destination, 0.0) + remapped.pop(source)
    return remapped


def execute(requested, prior, tradable, rate, market):
    """Leave blocked purchases in cash and retain untradable holdings."""
    frozen = {s: w for s, w in prior.items() if s not in tradable}
    orders = {s: w for s, w in requested.items() if s in tradable}
    names = (prior.keys() | orders.keys()) - frozen.keys()
    if market == "a_share":
        # Sell first and scale purchases to the cash remaining after fees.
        base = {s: min(prior.get(s, 0), orders.get(s, 0)) for s in names}
        sales = sum(prior.get(s, 0) - base[s] for s in names)
        cash = 1 - sum(prior.values()) + sales * (1 - rate)
        buys = sum(orders.values()) - sum(base.values())
        scale = min(1, max(cash, 0) / (1 + rate) / buys) if buys > 0 else 0
        orders = {s: base[s] + scale * (w - base[s]) for s, w in orders.items()}
    elif orders:
        scale = min(1, max(0, 1 - sum(frozen.values())) / sum(orders.values()))
        orders = {s: w * scale for s, w in orders.items()}
    turnover = sum(abs(orders.get(s, 0) - prior.get(s, 0)) for s in names)
    return {s: w for s, w in (orders | frozen).items() if w > 0}, turnover


def backtest_weight_schedule(
    schedule: pd.DataFrame,
    weekly_panel: pd.DataFrame,
    daily: pd.DataFrame,
    rate: float,
    market_name: str,
    corporate_actions: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run continuous-wealth portfolios from target weights and interval returns."""

    weekly = normalize_panel(weekly_panel)
    if corporate_actions is not None and not corporate_actions.empty:
        corporate_actions = normalize_panel(corporate_actions)
        require_columns(
            corporate_actions,
            ("effective_date", "source_symbol", "destination_symbol"),
            "corporate_actions",
        )
        corporate_actions["effective_date"] = pd.to_datetime(
            corporate_actions["effective_date"], errors="raise"
        )
        corporate_actions["source_symbol"] = corporate_actions["source_symbol"].astype(str)
        corporate_actions["destination_symbol"] = corporate_actions[
            "destination_symbol"
        ].astype(str)
    quotes = normalize_panel(daily).set_index(["date", "symbol"], verify_integrity=True)
    prices = quotes[["raw_close", "adj_close", "volume"]]
    executable = (prices.gt(0) & np.isfinite(prices)).all(axis=1)
    trading = executable[executable].groupby(level=0)
    tradable = {date: set(rows.index.get_level_values(1)) for date, rows in trading}
    # Use the last observed price to mark a suspended position.
    close = quotes.adj_close.where(quotes.adj_close.gt(0)).unstack().sort_index().ffill()
    key = weekly.set_index(["signal_date", "symbol"], verify_integrity=True)
    realized = key.get("holding_return", key.forward_return).dropna().to_dict()
    terminal = set(key.index[key.terminal.eq(1)]) if "terminal" in key else set()
    # A suspended stock may leave the index before its share conversion.
    conversions = {}
    if corporate_actions is not None and "share_ratio" in corporate_actions:
        raw = quotes.raw_close.where(quotes.raw_close.gt(0)).unstack().sort_index().ffill()
        intervals = schedule[["signal_date", "execution_date", "next_execution_date"]].drop_duplicates()
        for event in corporate_actions.dropna(subset=["share_ratio"]).itertuples():
            date = event.effective_date
            active = intervals[(intervals.execution_date < date) & (intervals.next_execution_date >= date)]
            for row in active.itertuples():
                src, dst = event.source_symbol, event.destination_symbol
                ratio = event.share_ratio * raw.at[date, dst] / raw.at[row.execution_date, src]
                growth = close.at[row.next_execution_date, dst] / close.at[date, dst]
                conversions[row.signal_date, src] = ratio * growth - 1
    nav_rows: list[dict] = []
    holding_rows: list[dict] = []

    for strategy, path in schedule.groupby("strategy", sort=True):
        wealth = 1.0
        pretrade: dict[str, float] = {}
        previous_execution: pd.Timestamp | None = None
        for signal_date, group in path.groupby("signal_date", sort=True):
            execution_date = pd.Timestamp(group["execution_date"].iloc[0])
            next_execution_date = pd.Timestamp(group["next_execution_date"].iloc[0])
            pretrade = remap_weights_for_actions(
                pretrade, corporate_actions, previous_execution, execution_date
            )
            requested = group.set_index("symbol").target_weight.to_dict()
            available = tradable.get(execution_date, set())
            target, turnover = execute(requested, pretrade, available, rate, market_name)
            cost_fraction = rate * turnover
            cost_amount = wealth * cost_fraction
            end_values = {}
            gross_return = 0.0
            for symbol, weight in target.items():
                key = (signal_date, symbol)
                change = realized.get(key, conversions.get(key))
                if change is None:
                    if key in terminal or symbol not in close:
                        raise ValueError(f"Missing holding return for {symbol} at {signal_date}")
                    change = close.at[next_execution_date, symbol] / close.at[execution_date, symbol] - 1
                if not np.isfinite(change) or change < -1:
                    raise ValueError(f"Invalid holding return for {symbol} at {signal_date}")
                gross_return += weight * change
                if key not in terminal and change > -1:
                    end_values[symbol] = weight * (1 + change)

            # A-share purchases are cash constrained. US fees reduce starting wealth.
            if market_name == "a_share":
                net_return = gross_return - cost_fraction
                denominator = 1 + net_return
            else:
                net_return = (1 - cost_fraction) * (1 + gross_return) - 1
                denominator = 1 + gross_return
            wealth *= 1 + net_return
            pretrade = {symbol: value / denominator for symbol, value in end_values.items()}
            nav_rows.append(
                {
                    "strategy": strategy,
                    "weighting_method": group["weighting_method"].iloc[0],
                    "signal_date": signal_date,
                    "execution_date": execution_date,
                    "next_execution_date": next_execution_date,
                    "gross_return": gross_return,
                    "net_return": net_return,
                    "wealth": wealth,
                    "two_sided_turnover": turnover,
                    "cost_amount": cost_amount,
                    "cost_fraction": cost_fraction,
                }
            )
            holding_rows.extend(
                {
                    "strategy": strategy,
                    "signal_date": signal_date,
                    "execution_date": execution_date,
                    "symbol": symbol,
                    "executed_weight": weight,
                }
                for symbol, weight in target.items()
            )
            previous_execution = execution_date
    return pd.DataFrame(nav_rows), pd.DataFrame(holding_rows)


def benchmark_path(
    benchmark: pd.DataFrame,
    intervals: pd.DataFrame,
    value_column: str = "total_return_index",
) -> pd.DataFrame:
    """Convert a total-return index level into the portfolio holding intervals."""

    data = normalize_panel(benchmark)
    require_columns(data, ("date", value_column), "benchmark_total_return")
    values = data[["date", value_column]].dropna().sort_values("date")
    rows: list[dict] = []
    for interval in intervals.drop_duplicates(
        ["execution_date", "next_execution_date"]
    ).itertuples(index=False):
        start = values.loc[values["date"].le(interval.execution_date), value_column]
        end = values.loc[values["date"].le(interval.next_execution_date), value_column]
        if start.empty or end.empty:
            raise RuntimeError("Benchmark does not cover all portfolio intervals")
        interval_return = float(end.iloc[-1] / start.iloc[-1] - 1.0)
        rows.append(
            {
                "strategy": "OfficialTotalReturnIndex",
                "weighting_method": "official_benchmark",
                "signal_date": interval.signal_date,
                "execution_date": interval.execution_date,
                "next_execution_date": interval.next_execution_date,
                "gross_return": interval_return,
                "net_return": interval_return,
                "two_sided_turnover": 0.0,
                "cost_amount": 0.0,
                "cost_fraction": 0.0,
            }
        )
    output = pd.DataFrame(rows).sort_values("execution_date")
    output["wealth"] = (1.0 + output["net_return"]).cumprod()
    return output


def performance_summary(nav: pd.DataFrame, market_name: str, periods_per_year: int = 52) -> dict:
    """Summarize a weekly net-return path."""

    returns = pd.to_numeric(nav["net_return"], errors="coerce").dropna()
    if returns.empty:
        return {}
    wealth = (1.0 + returns).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    volatility = float(returns.std(ddof=1) * np.sqrt(periods_per_year))
    years = len(returns) / periods_per_year
    if market_name == "us_stock":
        years = (nav.next_execution_date.max() - nav.execution_date.min()).days / 365.25
    return {
        "observations": int(len(returns)),
        "annual_return": float(wealth.iloc[-1] ** (1.0 / years) - 1.0),
        "annual_volatility": volatility,
        "sharpe_ratio": (
            float(returns.mean() / returns.std(ddof=1) * np.sqrt(periods_per_year))
            if volatility > 0.0
            else np.nan
        ),
        "maximum_drawdown": float(drawdown.min()),
        "final_wealth": float(wealth.iloc[-1]),
        "average_two_sided_turnover": nav.two_sided_turnover.mean(),
        "cost_share_of_initial_wealth": nav.cost_amount.sum(),
    }


def build_portfolios(targets, daily, weekly, benchmark, portfolio, market, market_name, output, actions):
    weights = build_weight_schedule(targets, weekly, daily, portfolio)
    nav, holdings = backtest_weight_schedule(
        weights, weekly, daily, market["one_way_cost_bps"] / 10000, market_name, actions
    )
    official = benchmark_path(benchmark, targets, market["benchmark_value_column"])
    nav = pd.concat([nav, official], ignore_index=True)
    summary = pd.DataFrame([
        {"strategy": name, **performance_summary(path, market_name)}
        for name, path in nav.groupby("strategy")
    ])
    nav.to_csv(output / "portfolio_returns.csv", index=False)
    holdings.to_parquet(output / "portfolio_holdings.parquet", index=False)
    summary.to_csv(output / "performance_summary.csv", index=False)
    return nav, summary
