"""Simulation Kernel - Injected Clock Port Abstraction.

Decouples the Discrete Event Simulation (DES) kernel from wall-clock time.
Allows deterministic replay, fast-forward time jumps, and precision scheduling.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass


class ClockPort(ABC):
    """Abstract port for time retrieval and time advancement."""

    @abstractmethod
    def now(self) -> float:
        """Returns the current simulation or wall time in seconds."""

    @abstractmethod
    def advance_to(self, target_time: float) -> None:
        """Advances clock to the given timestamp. Raises if target < now."""

    @abstractmethod
    def reset(self, start_time: float = 0.0) -> None:
        """Resets clock to initial time."""


@dataclass
class VirtualClock(ClockPort):
    """Deterministic virtual clock driven strictly by simulation events.

    Does not tick with wall-clock time; time advances monotonically as
    events are popped from the priority queue.
    """

    _current_time: float = 0.0

    def now(self) -> float:
        return self._current_time

    def advance_to(self, target_time: float) -> None:
        if target_time < self._current_time:
            raise ValueError(
                f"Clock cannot move backwards: target {target_time:.3f} < current {self._current_time:.3f}"
            )
        self._current_time = target_time

    def reset(self, start_time: float = 0.0) -> None:
        self._current_time = start_time


class SystemWallClock(ClockPort):
    """Wall-clock time adapter for real-time paced simulations."""

    def __init__(self) -> None:
        self._start_epoch = time.time()

    def now(self) -> float:
        return time.time() - self._start_epoch

    def advance_to(self, target_time: float) -> None:
        current = self.now()
        if target_time > current:
            time.sleep(target_time - current)

    def reset(self, start_time: float = 0.0) -> None:
        self._start_epoch = time.time() - start_time
