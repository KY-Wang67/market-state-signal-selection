"""Shared utilities used by the reproduction pipeline."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DATE_COLUMNS = (
    "train_start",
    "train_end",
    "valid_start",
    "valid_end",
    "test_start",
    "test_end",
)
ALPHA_COLUMNS = tuple(f"alpha101_{i:03d}" for i in range(1, 102))


def load_config(path: str | Path) -> dict:
    """Read the public JSON configuration."""

    config_path = Path(path).expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["_root"] = str(config_path.parent)
    return config


def resolve_path(config: dict, value: str | Path | None) -> Path | None:
    """Resolve a configured path relative to the repository root."""

    if value in (None, ""):
        return None
    path = Path(value).expanduser()
    root = Path(config["_root"])
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def set_random_seed(seed: int) -> None:
    """Set the shared Python and NumPy random seed."""

    random.seed(int(seed))
    np.random.seed(int(seed))


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV or Parquet table."""

    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(file_path)
    if suffix in {".csv", ".txt"}:
        return pd.read_csv(file_path, dtype={"source_symbol": str, "destination_symbol": str})
    raise ValueError(f"Unsupported table format: {file_path}")


def require_columns(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    """Fail early when a required input field is absent."""

    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise KeyError(f"{name} is missing required columns: {missing}")


def parse_windows(config: dict) -> pd.DataFrame:
    """Return the common rolling windows as a typed table."""

    windows = pd.DataFrame(config["windows"]).copy()
    require_columns(windows, ("window_id", *DATE_COLUMNS), "windows")
    for column in DATE_COLUMNS:
        windows[column] = pd.to_datetime(windows[column], errors="raise")
    return windows.sort_values("test_start").reset_index(drop=True)


def normalize_panel(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize common identifier and date fields without changing values."""

    output = frame.copy()
    for column in ("date", "signal_date", "execution_date", "next_execution_date"):
        if column in output:
            output[column] = pd.to_datetime(output[column], errors="raise")
    if "symbol" in output:
        output["symbol"] = output["symbol"].astype(str).str.strip()
    return output


def compound_return(values: Iterable[float]) -> float:
    """Compound simple returns."""

    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    return float(np.prod(1.0 + array) - 1.0) if len(array) else np.nan


def capped_weights(values: pd.Series, cap: float) -> pd.Series:
    """Normalize positive values while enforcing a feasible long-only cap."""

    raw = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if raw.isna().any() or raw.le(0.0).any():
        raise ValueError("Portfolio weights require finite positive inputs")
    effective_cap = max(float(cap), 1.0 / len(raw))
    output = pd.Series(0.0, index=raw.index, dtype=float)
    active = pd.Series(True, index=raw.index)
    remaining = 1.0
    while active.any():
        proposal = raw.loc[active] / raw.loc[active].sum() * remaining
        breached = proposal.gt(effective_cap + 1e-14)
        if not breached.any():
            output.loc[proposal.index] = proposal
            break
        capped = proposal.index[breached]
        output.loc[capped] = effective_cap
        active.loc[capped] = False
        remaining = 1.0 - float(output.sum())
    return output / output.sum()


def trailing_volatility(
    daily: pd.DataFrame,
    signal_dates: Iterable[pd.Timestamp],
    lookback: int,
    minimum_observations: int,
) -> pd.DataFrame:
    """Compute stock volatility known at each signal-date close."""

    require_columns(daily, ("date", "symbol", "adj_close"), "daily_panel")
    data = normalize_panel(daily[["date", "symbol", "adj_close"]])
    data["adj_close"] = pd.to_numeric(data["adj_close"], errors="coerce")
    data = data.sort_values(["symbol", "date"])
    data["daily_return"] = data.groupby("symbol", sort=False)["adj_close"].pct_change(
        fill_method=None
    )
    rolling = data.groupby("symbol", sort=False)["daily_return"].rolling(
        int(lookback), min_periods=int(minimum_observations)
    )
    data["volatility"] = rolling.std().reset_index(level=0, drop=True)
    keep_dates = pd.DatetimeIndex(pd.to_datetime(list(signal_dates))).unique()
    return data.loc[
        data["date"].isin(keep_dates), ["date", "symbol", "volatility"]
    ].rename(columns={"date": "signal_date"})


def inverse_volatility_weights(
    symbols: list[str],
    volatility: pd.DataFrame,
    cap: float,
) -> pd.Series:
    """Return capped inverse-volatility weights, with equal-weight fallback."""

    index = pd.Index(symbols, name="symbol")
    if volatility.empty or not {"symbol", "volatility"}.issubset(volatility.columns):
        return pd.Series(1.0 / len(index), index=index)
    vol = volatility.set_index("symbol")["volatility"].reindex(index)
    valid = vol.notna() & np.isfinite(vol) & vol.gt(0.0)
    if not valid.all():
        return pd.Series(1.0 / len(index), index=index)
    return capped_weights(1.0 / vol, cap)


def buffered_names(
    scores: pd.Series,
    current: list[str],
    *,
    holdings: int,
    entry_rank: int,
    exit_rank: int,
    maximum_replacements: int,
) -> list[str]:
    """Apply the buffered ranking rule and separate forced departures."""

    ranking = scores.dropna().sort_index().sort_values(ascending=False, kind="stable")
    if len(ranking) < holdings:
        raise ValueError("Too few eligible stocks for the portfolio")
    ranks = {symbol: rank for rank, symbol in enumerate(ranking.index, start=1)}
    if not current:
        return ranking.head(holdings).index.tolist()

    # Names absent from the current eligible universe are forced departures.
    selected = [symbol for symbol in dict.fromkeys(current) if symbol in ranks]
    voluntary_exits = sorted(
        [symbol for symbol in selected if ranks[symbol] > exit_rank],
        key=lambda symbol: ranks[symbol],
        reverse=True,
    )
    entrants = [
        symbol for symbol in ranking.head(entry_rank).index if symbol not in selected
    ]
    replacements = min(
        int(maximum_replacements), len(voluntary_exits), len(entrants)
    )
    for symbol in voluntary_exits[:replacements]:
        selected.remove(symbol)
    selected.extend(entrants[:replacements])
    for symbol in ranking.index:
        if symbol not in selected:
            selected.append(symbol)
        if len(selected) == holdings:
            break
    return selected[:holdings]


def write_json(path: str | Path, payload: dict | list) -> None:
    """Write readable JSON with NumPy values converted to Python scalars."""

    def convert(value):
        if isinstance(value, dict):
            return {str(key): convert(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(item) for item in value]
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return None if not np.isfinite(value) else float(value)
        if isinstance(value, (pd.Timestamp,)):
            return value.isoformat()
        return value

    Path(path).write_text(
        json.dumps(convert(payload), indent=2, ensure_ascii=False), encoding="utf-8"
    )
