"""Simulation Kernel - Discrete Event Priority Queue.

Typed event wrappers and priority heap for deterministic event ordering.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass(order=True)
class ScheduledEvent:
    """An event scheduled to fire at a specific timestamp in the virtual timeline."""

    timestamp: float
    priority: int = field(default=10)  # Lower number = higher priority
    event_id: int = field(default=0)
    event_type: str = field(default="", compare=False)
    payload: Any = field(default=None, compare=False)
    handler: Callable[[float, Any], None] | None = field(default=None, compare=False)


class EventQueue:
    """Min-heap priority queue storing pending simulation events."""

    def __init__(self) -> None:
        self._heap: list[ScheduledEvent] = []
        self._counter: int = 0

    def push(
        self,
        timestamp: float,
        event_type: str,
        payload: Any = None,
        priority: int = 10,
        handler: Callable[[float, Any], None] | None = None,
    ) -> ScheduledEvent:
        """Pushes a new scheduled event onto the heap."""
        self._counter += 1
        event = ScheduledEvent(
            timestamp=timestamp,
            priority=priority,
            event_id=self._counter,
            event_type=event_type,
            payload=payload,
            handler=handler,
        )
        heapq.heappush(self._heap, event)
        return event

    def pop(self) -> ScheduledEvent:
        """Pops the next chronological event."""
        if not self._heap:
            raise IndexError("pop from an empty event queue")
        return heapq.heappop(self._heap)

    def peek(self) -> ScheduledEvent | None:
        """Inspects next event without removing it."""
        return self._heap[0] if self._heap else None

    def is_empty(self) -> bool:
        return len(self._heap) == 0

    def __len__(self) -> int:
        return len(self._heap)

    def clear(self) -> None:
        self._heap.clear()
        self._counter = 0
