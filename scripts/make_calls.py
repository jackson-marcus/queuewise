"""Synthetic hourly call-arrival history: weekly pattern + trend + events.

Usage:
    uv run python scripts/make_calls.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from queuewise.settings import get_config, resolve_path


def generate(n_weeks: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hours = np.arange(n_weeks * 7 * 24)
    hour_of_day = hours % 24
    day_of_week = (hours // 24) % 7

    intraday = np.exp(-((hour_of_day - 11) ** 2) / 14) + 0.7 * np.exp(
        -((hour_of_day - 15) ** 2) / 10
    )
    weekday_factor = np.where(day_of_week < 5, 1.0, 0.35)
    trend = 1 + 0.004 * (hours / (7 * 24))
    base_rate = 55 * intraday * weekday_factor * trend
    # Marketing-campaign spikes on random weekdays.
    for _ in range(6):
        day = int(rng.integers(5, n_weeks * 7 - 1))
        if day % 7 < 5:
            base_rate[day * 24 + 9 : day * 24 + 17] *= rng.uniform(1.4, 1.9)
    arrivals = rng.poisson(np.maximum(base_rate, 0.05))
    return pd.DataFrame(
        {
            "hour": hours,
            "hour_of_day": hour_of_day,
            "day_of_week": day_of_week,
            "week": hours // (7 * 24),
            "arrivals": arrivals,
        }
    )


def main() -> None:
    cfg = get_config()["data"]
    df = generate(cfg["n_weeks"], cfg["seed"])
    out = resolve_path(cfg["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "calls.parquet", index=False)
    print(f"Wrote {len(df):,} hours over {cfg['n_weeks']} weeks -> {out}")


if __name__ == "__main__":
    main()
