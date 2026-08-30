"""Erlang-C math, forecaster quality, DES behavior, API contract."""

import itertools

import pytest
from fastapi.testclient import TestClient

from queuewise.api.main import create_app
from queuewise.models.staffing import agents_required, erlang_c, service_level, train_forecaster
from queuewise.simulation.des import simulate_hour, simulate_replicated


def test_erlang_c_known_values():
    # 20 erlangs offered (300 calls/hr x 240s AHT), 21 agents: heavy waiting.
    p_wait_21 = erlang_c(300, 240, 21)
    p_wait_28 = erlang_c(300, 240, 28)
    assert 0.7 < p_wait_21 <= 1.0
    assert p_wait_28 < p_wait_21
    assert erlang_c(300, 240, 15) == 1.0  # unstable: agents < erlangs


def test_service_level_monotone_in_agents():
    levels = [service_level(120, 240, n, 30) for n in range(9, 20)]
    assert all(b >= a - 1e-9 for a, b in itertools.pairwise(levels))


def test_agents_required_hits_target():
    req = agents_required(120)
    assert req["expected_service_level"] >= 0.8
    assert req["scheduled_agents"] > req["productive_agents"]


def test_forecaster_beats_useful_threshold(calls):
    _, metrics = train_forecaster(calls)
    assert metrics["mape_busy_hours"] < 0.3
    assert metrics["mape_busy_hours"] > 0.0


def test_sim_service_improves_with_agents():
    lean = simulate_replicated(120, 8)
    staffed = simulate_replicated(120, 14)
    assert staffed["mean_service_level"] > lean["mean_service_level"]
    assert staffed["mean_abandon_rate"] < lean["mean_abandon_rate"]


def test_sim_conservation():
    result = simulate_hour(100, 10, seed=3)
    assert result.answered + result.abandoned <= result.offered
    assert result.within_target <= result.answered


def test_sim_agrees_with_erlang_when_patient():
    """With near-infinite patience, DES should land near Erlang-C's level."""
    from queuewise.settings import get_config

    cfg = get_config()["simulation"]
    original = cfg["patience_mean_seconds"]
    cfg["patience_mean_seconds"] = 100000
    try:
        req = agents_required(100)
        sim = simulate_replicated(100, req["productive_agents"])
        assert abs(sim["mean_service_level"] - req["expected_service_level"]) < 0.12
    finally:
        cfg["patience_mean_seconds"] = original


@pytest.fixture()
def client():
    return TestClient(create_app())


def test_api_staff_and_simulate(client):
    r = client.get("/staff", params={"rate": 90})
    assert r.status_code == 200
    body = r.json()
    assert body["productive_agents"] >= 1
    assert "simulation" in body
    rs = client.post("/simulate", json={"arrival_rate_per_hour": 90, "n_agents": 12})
    assert rs.status_code == 200
    assert 0 <= rs.json()["mean_service_level"] <= 1


def test_api_simulate_kernel(client):
    r = client.post(
        "/simulate/kernel",
        json={"arrival_rate_per_hour": 120, "n_agents": 10, "duration_seconds": 3600},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["clock"] == "virtual"
    assert body["offered"] > 0
    assert body["answered"] + body["abandoned"] == body["offered"]
    assert 0.0 <= body["service_level"] <= 100.0
    # Invalid payloads are rejected like the other endpoints.
    assert client.post("/simulate/kernel", json={"arrival_rate_per_hour": 120}).status_code == 422


def test_api_validates(client):
    assert client.get("/staff", params={"rate": -5}).status_code == 422
