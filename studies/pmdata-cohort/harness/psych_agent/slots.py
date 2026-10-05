"""Optional process-local llama.cpp slot leases; no server or model changes.

All clients of one inference service must share this pool for its guarantees to
hold. It cannot coordinate other processes or preserve cache against external
requests. Slot placement is a performance choice, not a semantic cache identity.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import math
import threading
import time
from urllib.parse import urlsplit


class SlotLeaseTimeout(TimeoutError):
    pass


class SlotPhaseError(RuntimeError):
    pass


class SlotPool:
    def __init__(self, explorer_slots=(0, 1, 2), shared_slots=(3, 4, 5, 6, 7)):
        self.explorer_slots = tuple(explorer_slots)
        self.shared_slots = tuple(shared_slots)
        all_slots = self.explorer_slots + self.shared_slots
        if (not self.shared_slots or any(type(slot) is not int or slot < 0 for slot in all_slots)
                or len(set(all_slots)) != len(all_slots)):
            raise ValueError("Slot IDs must be distinct nonnegative integers with a nonempty shared pool")
        self._available = deque(self.shared_slots)
        self._busy_explorers = set()
        self._active_leases = 0
        self._phase = "search"
        self._phase_context = False
        self._condition = threading.Condition()

    @property
    def current_phase(self):
        with self._condition:
            return self._phase

    @contextmanager
    def phase(self, name):
        """Temporarily use all configured slots for validation after search joins.

        Switching never waits for or cancels active work: the coordinator must
        join every search/child request first. Fixed explorer requests are
        rejected inside validation. Cache preservation is not guaranteed when
        validation deliberately borrows the former explorer slots.
        """
        if name != "validation":
            raise ValueError("Only an explicit validation phase is supported")
        with self._condition:
            if self._active_leases or self._phase_context or self._phase != "search":
                raise SlotPhaseError("Validation requires all search and child leases to finish first")
            self._phase = name
            self._phase_context = True
            self._available = deque(sorted(self.explorer_slots + self.shared_slots))
        try:
            yield self
        finally:
            with self._condition:
                if self._active_leases:
                    # Do not restore overlapping fixed/shared ownership while
                    # callers still hold validation leases. Fail closed.
                    raise SlotPhaseError("Validation phase ended with active requests; wait for all requests before leaving")
                self._phase = "search"
                self._phase_context = False
                self._available = deque(self.shared_slots)
                self._condition.notify_all()

    @contextmanager
    def lease(self, purpose, explorer_slot=None, *, timeout=180):
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("Slot lease timeout must be finite and nonnegative")
        fixed = purpose == "explorer"
        if fixed and (type(explorer_slot) is not int or explorer_slot not in self.explorer_slots):
            raise ValueError("Explorer must have a reserved slot in this pool")
        deadline = time.monotonic() + timeout
        with self._condition:
            if fixed and self._phase != "search":
                raise SlotPhaseError("Explorer requests cannot run during the validation phase")
            while ((explorer_slot in self._busy_explorers) if fixed else not self._available):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SlotLeaseTimeout("Timed out waiting for a local inference slot; no request was sent")
                self._condition.wait(remaining)
                if fixed and self._phase != "search":
                    raise SlotPhaseError("Explorer requests cannot run during the validation phase")
            if fixed:
                slot = explorer_slot
                self._busy_explorers.add(slot)
            else:
                slot = self._available.popleft()
            self._active_leases += 1
        try:
            yield slot
        finally:
            with self._condition:
                if fixed:
                    self._busy_explorers.remove(slot)
                else:
                    self._available.append(slot)
                self._active_leases -= 1
                self._condition.notify_all()


_POOLS = {}
_POOLS_LOCK = threading.Lock()


def get_slot_pool(endpoint, *, explorer_count=3):
    """Return an origin's eight-slot pool with 1..4 reserved explorer slots.

    Use the same hostname across clients; DNS aliases and other processes are
    intentionally not discovered. URL paths do not create separate server pools.
    A pool's layout is fixed on first use. Conflicting requests fail explicitly
    instead of silently sharing an incompatible layout or overlapping pools.
    """
    if type(explorer_count) is not int or not 1 <= explorer_count <= 4:
        raise ValueError("explorer_count must be an integer from 1 to 4")
    parts = urlsplit(endpoint)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("Slot pool requires an HTTP(S) inference endpoint")
    origin = (parts.scheme, parts.hostname.lower(), parts.port or (443 if parts.scheme == "https" else 80))
    explorer_slots = tuple(range(explorer_count))
    shared_slots = tuple(range(explorer_count, 8))
    with _POOLS_LOCK:
        if origin not in _POOLS:
            _POOLS[origin] = SlotPool(explorer_slots=explorer_slots, shared_slots=shared_slots)
        elif (_POOLS[origin].explorer_slots != explorer_slots
              or _POOLS[origin].shared_slots != shared_slots):
            raise ValueError("This inference origin already has a different slot layout; "
                             "all clients must use the same explorer_count")
        return _POOLS[origin]
