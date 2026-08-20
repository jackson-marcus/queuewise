"""Discrete-event simulation of an M/M/c queue with caller abandonment.

Pure-Python event loop (no simpy dependency): arrivals, service completions,
and abandonment races. Validates Erlang-C staffing under the abandonment
behavior the analytic model ignores.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from queuewise.settings import get_config


@dataclass
class SimResult:
    offered: int
    answered: int
    abandoned: int
    within_target: int

    @property
    def service_level(self) -> float:
        return self.within_target / max(self.offered, 1)

    @property
    def abandon_rate(self) -> float:
        return self.abandoned / max(self.offered, 1)

    def as_dict(self) -> dict:
        return {
            "offered": self.offered,
            "answered": self.answered,
            "abandoned": self.abandoned,
            "service_level": round(self.service_level, 4),
            "abandon_rate": round(self.abandon_rate, 4),
        }


def simulate_hour(
    arrival_rate_per_hour: float, n_agents: int, seed: int = 0, duration: float = 3600.0
) -> SimResult:
    cfg = get_config()
    aht = cfg["service"]["aht_seconds"]
    target = cfg["service"]["target_answer_seconds"]
    patience_mean = cfg["simulation"]["patience_mean_seconds"]
    rng = np.random.default_rng(seed)

    # Pre-draw arrivals over the hour.
    n_arrivals = rng.poisson(arrival_rate_per_hour * duration / 3600)
    arrival_times = np.sort(rng.uniform(0, duration, n_arrivals))

    free_agents = n_agents
    queue: list[tuple[float, float]] = []  # (arrival_time, abandon_time)
    events: list[tuple[float, str, int]] = []  # (time, kind, id)
    for i, t in enumerate(arrival_times):
        heapq.heappush(events, (float(t), "arrival", i))

    answered = abandoned = within = 0
    abandon_time = {}

    def start_service(now: float, arrived_at: float):
        nonlocal answered, within, free_agents
        free_agents -= 1
        answered += 1
        if now - arrived_at <= target:
            within += 1
        heapq.heappush(events, (now + float(rng.exponential(aht)), "done", -1))

    while events:
        now, kind, ident = heapq.heappop(events)
        if kind == "arrival":
            patience = float(rng.exponential(patience_mean))
            if free_agents > 0:
                start_service(now, now)
            else:
                abandon_time[ident] = now + patience
                queue.append((now, ident))
                heapq.heappush(events, (now + patience, "abandon", ident))
        elif kind == "abandon":
            still_queued = [(t, i) for t, i in queue if i == ident]
            if still_queued:
                queue.remove(still_queued[0])
                abandoned += 1
        elif kind == "done":
            free_agents += 1
            while queue and free_agents > 0:
                arrived_at, waiting_id = queue.pop(0)
                if abandon_time.get(waiting_id, float("inf")) <= now:
                    continue  # already abandoned (event pending)
                start_service(now, arrived_at)
                abandon_time[waiting_id] = float("inf")
                break

    return SimResult(
        offered=int(n_arrivals), answered=answered, abandoned=abandoned, within_target=within
    )


def simulate_replicated(arrival_rate_per_hour: float, n_agents: int) -> dict:
    reps = get_config()["simulation"]["replications"]
    results = [simulate_hour(arrival_rate_per_hour, n_agents, seed=s) for s in range(reps)]
    return {
        "replications": reps,
        "mean_service_level": round(float(np.mean([r.service_level for r in results])), 4),
        "mean_abandon_rate": round(float(np.mean([r.abandon_rate for r in results])), 4),
        "worst_service_level": round(float(min(r.service_level for r in results)), 4),
    }
