"""API routes: /staff, /simulate, /forecast-week, /health."""

from __future__ import annotations

import functools
import logging
import pickle

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from queuewise.models.staffing import FEATURES, agents_required
from queuewise.settings import get_config, resolve_path
from queuewise.simulation.des import simulate_replicated

logger = logging.getLogger(__name__)
router = APIRouter()


class SimRequest(BaseModel):
    arrival_rate_per_hour: float = Field(gt=0, le=5000)
    n_agents: int = Field(ge=1, le=500)


@functools.lru_cache(maxsize=1)
def _forecaster():
    path = resolve_path(get_config()["data"]["artifacts_dir"]) / "forecaster.pkl"
    if not path.exists():
        raise FileNotFoundError("No forecaster; run make_calls.py + models.train")
    with open(path, "rb") as f:
        return pickle.load(f)


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/staff")
def staff(rate: float = Query(gt=0, le=5000)) -> dict:
    req = agents_required(rate)
    sim = simulate_replicated(rate, req["productive_agents"])
    return {"arrival_rate_per_hour": rate, **req, "simulation": sim}


@router.post("/simulate")
def simulate(request: SimRequest) -> dict:
    return {
        "arrival_rate_per_hour": request.arrival_rate_per_hour,
        "n_agents": request.n_agents,
        **simulate_replicated(request.arrival_rate_per_hour, request.n_agents),
    }


@router.get("/forecast-week")
def forecast_week() -> dict:
    try:
        bundle = _forecaster()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    model, last_week = bundle["model"], bundle["last_week"]
    rows = []
    for day in range(7):
        for hour in range(24):
            rows.append({"hour_of_day": hour, "day_of_week": day, "week": last_week + 1})
    frame = pd.DataFrame(rows)
    pred = np.maximum(model.predict(frame[FEATURES]), 0)
    frame["forecast_arrivals"] = np.round(pred, 1)
    frame["scheduled_agents"] = [
        agents_required(float(p))["scheduled_agents"] if p > 1 else 0 for p in pred
    ]
    return {
        "week": int(last_week + 1),
        "hours": frame.to_dict(orient="records"),
        "peak_agents": int(frame["scheduled_agents"].max()),
        "agent_hours": int(frame["scheduled_agents"].sum()),
    }
