"""Simulation Kernel - Core Discrete Event Engine & Queue Simulator.

Executes event-driven state transitions with injected clock ports,
enabling deterministic virtual time stepping and fast-forward execution.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from queuewise.kernel.clock import ClockPort, VirtualClock
from queuewise.kernel.events import EventQueue, ScheduledEvent


class SimulationKernel:
    """Deterministic Discrete Event Simulation (DES) execution engine."""

    def __init__(self, clock: ClockPort | None = None) -> None:
        self.clock = clock or VirtualClock()
        self.event_queue = EventQueue()
        self._handlers: dict[str, Callable[[float, Any], None]] = {}
        self.events_processed: int = 0

    def register_handler(self, event_type: str, handler: Callable[[float, Any], None]) -> None:
        """Registers a global callback for a named event type."""
        self._handlers[event_type] = handler

    def schedule(
        self,
        delay: float,
        event_type: str,
        payload: Any = None,
        priority: int = 10,
        handler: Callable[[float, Any], None] | None = None,
    ) -> ScheduledEvent:
        """Schedules an event to occur `delay` seconds in the future."""
        target_time = self.clock.now() + delay
        return self.event_queue.push(
            timestamp=target_time,
            event_type=event_type,
            payload=payload,
            priority=priority,
            handler=handler,
        )

    def step(self) -> bool:
        """Advances clock to next event and dispatches it. Returns False if queue empty."""
        if self.event_queue.is_empty():
            return False

        event = self.event_queue.pop()
        self.clock.advance_to(event.timestamp)

        # Dispatch to event-specific or registered handler
        if event.handler is not None:
            event.handler(event.timestamp, event.payload)
        elif event.event_type in self._handlers:
            self._handlers[event.event_type](event.timestamp, event.payload)

        self.events_processed += 1
        return True

    def run_until(self, max_time: float) -> int:
        """Runs the simulation loop until clock reaches or exceeds max_time."""
        count = 0
        while not self.event_queue.is_empty():
            next_event = self.event_queue.peek()
            if next_event and next_event.timestamp > max_time:
                break
            self.step()
            count += 1
        self.clock.advance_to(max_time)
        return count

    def reset(self, start_time: float = 0.0) -> None:
        """Resets clock and clears event queue."""
        self.clock.reset(start_time)
        self.event_queue.clear()
        self.events_processed = 0


@dataclass(frozen=True)
class KernelSimulationResult:
    """Metrics collected from a discrete-event call center simulation."""

    offered: int
    answered: int
    abandoned: int
    within_target_sla: int
    avg_wait_seconds: float
    max_wait_seconds: float
    service_level_pct: float
    abandon_rate_pct: float
    agent_occupancy_pct: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "offered": self.offered,
            "answered": self.answered,
            "abandoned": self.abandoned,
            "within_target": self.within_target_sla,
            # Serialize as fractions (0-1) to match the analytic /simulate and
            # /staff endpoints; the internal *_pct fields stay in percent.
            "service_level": round(self.service_level_pct / 100.0, 4),
            "abandon_rate": round(self.abandon_rate_pct / 100.0, 4),
            "avg_wait_seconds": round(self.avg_wait_seconds, 2),
            "max_wait_seconds": round(self.max_wait_seconds, 2),
            "agent_occupancy": round(self.agent_occupancy_pct / 100.0, 4),
        }


class CallCenterQueueSimulator:
    """M/M/c+G queueing model with caller abandonment running on the DES kernel."""

    def __init__(
        self,
        n_agents: int,
        mean_service_seconds: float = 180.0,
        mean_patience_seconds: float = 120.0,
        target_answer_seconds: float = 20.0,
        clock: ClockPort | None = None,
        seed: int = 42,
    ) -> None:
        self.n_agents = n_agents
        self.mean_service_seconds = mean_service_seconds
        self.mean_patience_seconds = mean_patience_seconds
        self.target_answer_seconds = target_answer_seconds
        self.kernel = SimulationKernel(clock=clock)
        self.rng = np.random.default_rng(seed)

        # Simulation state
        self.free_agents = n_agents
        self.waiting_queue: list[
            tuple[int, float, float]
        ] = []  # (caller_id, arrival_time, abandon_time)
        self.caller_abandoned: dict[int, bool] = {}

        # Metric accumulators
        self.offered = 0
        self.answered = 0
        self.abandoned = 0
        self.within_sla = 0
        self.wait_times: list[float] = []
        self.busy_time_total = 0.0

        # Wire handlers
        self.kernel.register_handler("arrival", self._on_arrival)
        self.kernel.register_handler("abandonment", self._on_abandonment)
        self.kernel.register_handler("completion", self._on_service_completion)

    def generate_poisson_arrivals(
        self, arrival_rate_per_hour: float, duration_seconds: float
    ) -> None:
        """Pre-schedules Poisson arrivals over the simulation timeline."""
        expected_arrivals = arrival_rate_per_hour * (duration_seconds / 3600.0)
        n_arrivals = self.rng.poisson(expected_arrivals)
        arrival_times = np.sort(self.rng.uniform(0.0, duration_seconds, n_arrivals))

        for cid, t in enumerate(arrival_times):
            self.kernel.event_queue.push(
                timestamp=float(t),
                event_type="arrival",
                payload={"caller_id": cid, "arrived_at": float(t)},
            )
        self.offered = len(arrival_times)

    def _on_arrival(self, now: float, payload: dict[str, Any]) -> None:
        cid = payload["caller_id"]
        arrived_at = payload["arrived_at"]
        self.caller_abandoned[cid] = False

        if self.free_agents > 0:
            # Immediate service
            self.free_agents -= 1
            self.answered += 1
            self.within_sla += 1
            self.wait_times.append(0.0)
            service_duration = float(self.rng.exponential(self.mean_service_seconds))
            self.busy_time_total += service_duration
            self.kernel.schedule(service_duration, "completion", payload={"caller_id": cid})
        else:
            # Enqueue with patience timer
            patience = float(self.rng.exponential(self.mean_patience_seconds))
            abandon_time = arrived_at + patience
            self.waiting_queue.append((cid, arrived_at, abandon_time))
            self.kernel.schedule(patience, "abandonment", payload={"caller_id": cid})

    def _on_abandonment(self, now: float, payload: dict[str, Any]) -> None:
        cid = payload["caller_id"]
        # Check if caller is still in waiting queue
        for i, (q_cid, arr_time, _) in enumerate(self.waiting_queue):
            if q_cid == cid:
                self.waiting_queue.pop(i)
                self.abandoned += 1
                self.caller_abandoned[cid] = True
                self.wait_times.append(now - arr_time)
                break

    def _on_service_completion(self, now: float, payload: dict[str, Any]) -> None:
        # Check if another caller is waiting in queue
        while self.waiting_queue:
            next_cid, arr_time, abandon_time = self.waiting_queue.pop(0)
            if now > abandon_time:
                # Already abandoned
                continue
            # Serve next waiting caller
            wait = now - arr_time
            self.answered += 1
            if wait <= self.target_answer_seconds:
                self.within_sla += 1
            self.wait_times.append(wait)

            service_duration = float(self.rng.exponential(self.mean_service_seconds))
            self.busy_time_total += service_duration
            self.kernel.schedule(service_duration, "completion", payload={"caller_id": next_cid})
            return

        # No one waiting -> agent becomes free
        self.free_agents = min(self.n_agents, self.free_agents + 1)

    def run(self, duration_seconds: float = 3600.0) -> KernelSimulationResult:
        """Executes the simulation to completion."""
        self.kernel.run_until(duration_seconds)

        total_offered = max(self.offered, 1)
        sla_pct = (self.within_sla / total_offered) * 100.0
        abandon_pct = (self.abandoned / total_offered) * 100.0
        avg_wait = float(np.mean(self.wait_times)) if self.wait_times else 0.0
        max_wait = float(np.max(self.wait_times)) if self.wait_times else 0.0
        total_capacity = self.n_agents * duration_seconds
        occupancy = min(1.0, (self.busy_time_total / max(total_capacity, 1.0))) * 100.0

        return KernelSimulationResult(
            offered=self.offered,
            answered=self.answered,
            abandoned=self.abandoned,
            within_target_sla=self.within_sla,
            avg_wait_seconds=avg_wait,
            max_wait_seconds=max_wait,
            service_level_pct=sla_pct,
            abandon_rate_pct=abandon_pct,
            agent_occupancy_pct=occupancy,
        )
