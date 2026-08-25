"""Unit tests for the Simulation Kernel and Injected Clock Port in QueueWise."""

from __future__ import annotations

import pytest

from queuewise.kernel import (
    CallCenterQueueSimulator,
    EventQueue,
    KernelSimulationResult,
    SimulationKernel,
    VirtualClock,
)


def test_virtual_clock_advancement():
    clock = VirtualClock()
    assert clock.now() == 0.0

    clock.advance_to(15.5)
    assert clock.now() == 15.5

    # Moving backwards should raise ValueError
    with pytest.raises(ValueError, match="cannot move backwards"):
        clock.advance_to(10.0)

    clock.reset(5.0)
    assert clock.now() == 5.0


def test_event_queue_ordering():
    eq = EventQueue()
    eq.push(timestamp=10.0, event_type="late")
    eq.push(timestamp=2.0, event_type="early")
    eq.push(timestamp=5.0, event_type="mid")

    assert len(eq) == 3
    first = eq.pop()
    assert first.timestamp == 2.0
    assert first.event_type == "early"

    second = eq.pop()
    assert second.timestamp == 5.0

    third = eq.pop()
    assert third.timestamp == 10.0

    assert eq.is_empty()


def test_simulation_kernel_stepping():
    clock = VirtualClock()
    kernel = SimulationKernel(clock=clock)

    events_logged = []

    def handle_ping(ts, payload):
        events_logged.append((ts, payload))

    kernel.register_handler("ping", handle_ping)
    kernel.schedule(delay=5.0, event_type="ping", payload="first")
    kernel.schedule(delay=12.0, event_type="ping", payload="second")

    # Step 1
    assert kernel.step() is True
    assert clock.now() == 5.0
    assert events_logged == [(5.0, "first")]

    # Step 2
    assert kernel.step() is True
    assert clock.now() == 12.0
    assert len(events_logged) == 2

    # Step 3 (empty)
    assert kernel.step() is False


def test_call_center_queue_simulator_deterministic_run():
    clock = VirtualClock()
    sim = CallCenterQueueSimulator(
        n_agents=8,
        mean_service_seconds=180.0,
        mean_patience_seconds=120.0,
        target_answer_seconds=20.0,
        clock=clock,
        seed=42,
    )

    sim.generate_poisson_arrivals(arrival_rate_per_hour=120.0, duration_seconds=3600.0)
    res = sim.run(duration_seconds=3600.0)

    assert isinstance(res, KernelSimulationResult)
    assert res.offered > 0
    assert res.answered + res.abandoned == res.offered
    assert 0.0 <= res.service_level_pct <= 100.0
    assert 0.0 <= res.abandon_rate_pct <= 100.0
    assert res.agent_occupancy_pct > 0.0
    assert "service_level" in res.as_dict()
    assert clock.now() == 3600.0
