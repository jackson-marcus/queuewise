"""Erlang-C staffing math + arrival forecasting.

Erlang-C gives the classic analytic answer ("how many agents for an 80/30
service level"); the discrete-event simulator (simulation/des.py) then checks
it under abandonment, which Erlang-C ignores — the gap between the two is the
demo's teaching point.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from queuewise.settings import get_config

FEATURES = ["hour_of_day", "day_of_week", "week"]


def erlang_c(arrival_rate_per_hour: float, aht_seconds: float, n_agents: int) -> float:
    """P(wait > 0) for M/M/c. Returns 1.0 when unstable (rho >= 1)."""
    if arrival_rate_per_hour <= 0:
        return 0.0
    intensity = arrival_rate_per_hour * aht_seconds / 3600  # offered erlangs
    if n_agents <= intensity:
        return 1.0
    inv_sum = sum(intensity**k / math.factorial(k) for k in range(n_agents))
    top = intensity**n_agents / math.factorial(n_agents) * (n_agents / (n_agents - intensity))
    return top / (inv_sum + top)


def service_level(
    arrival_rate_per_hour: float, aht: float, n_agents: int, answer_within: float
) -> float:
    """P(answered within T) under M/M/c."""
    if arrival_rate_per_hour <= 0:
        return 1.0
    intensity = arrival_rate_per_hour * aht / 3600
    if n_agents <= intensity:
        return 0.0
    p_wait = erlang_c(arrival_rate_per_hour, aht, n_agents)
    return 1 - p_wait * math.exp(-(n_agents - intensity) * answer_within / aht)


def agents_required(arrival_rate_per_hour: float) -> dict:
    cfg = get_config()["service"]
    n = max(int(arrival_rate_per_hour * cfg["aht_seconds"] / 3600) + 1, 1)
    while (
        service_level(arrival_rate_per_hour, cfg["aht_seconds"], n, cfg["target_answer_seconds"])
        < cfg["target_service_level"]
    ):
        n += 1
        if n > 500:
            break
    scheduled = math.ceil(n / (1 - cfg["shrinkage"]))
    return {
        "productive_agents": n,
        "scheduled_agents": scheduled,
        "expected_service_level": round(
            service_level(
                arrival_rate_per_hour, cfg["aht_seconds"], n, cfg["target_answer_seconds"]
            ),
            4,
        ),
    }


def train_forecaster(df: pd.DataFrame) -> tuple[LGBMRegressor, dict]:
    cfg = get_config()
    split = df["week"].max() - cfg["forecast"]["test_weeks"]
    train, test = df[df["week"] <= split], df[df["week"] > split]
    model = LGBMRegressor(**cfg["forecast"]["lgbm"], random_state=42)
    model.fit(train[FEATURES], train["arrivals"])
    pred = np.maximum(model.predict(test[FEATURES]), 0)
    actual = test["arrivals"].to_numpy()
    busy = actual > 5
    mape_busy = float(np.mean(np.abs(actual[busy] - pred[busy]) / actual[busy]))
    naive = train.groupby(["day_of_week", "hour_of_day"])["arrivals"].mean()
    naive_pred = test.apply(lambda r: naive.loc[(r["day_of_week"], r["hour_of_day"])], axis=1)
    naive_mape = float(np.mean(np.abs(actual[busy] - naive_pred.to_numpy()[busy]) / actual[busy]))
    return model, {"mape_busy_hours": mape_busy, "naive_mape": naive_mape, "test_rows": len(test)}
