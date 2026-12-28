"""Coordinate runner ownership and cancellation in the single OASIS process."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Lock

from oasis.db.models import Database


class RunControl:
    """Serialize cancellation with the last dispatch check and finalization."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.cancelled = Event()
        self.finished: Future[None] = Future()

    def request_cancel(self) -> None:
        with self.lock:
            self.cancelled.set()

    def check_dispatch(self) -> None:
        # A call that passes this point is in flight and must settle.
        with self.lock:
            if self.cancelled.is_set():
                raise RunCancelled()


class RunConflict(ValueError):
    """This caller cannot claim the attempt or change its status."""


class RunCancelled(Exception):
    """The owner closed dispatch before the next model call."""


_active: dict[tuple[Path, str], RunControl] = {}
_registry_lock = Lock()


@contextmanager
def own_run(db: Database, run_id: str) -> Iterator[RunControl]:
    key = (db.db_path.resolve(), run_id)
    control = RunControl()
    with _registry_lock:
        if key in _active:
            raise RunConflict(f"Run {run_id!r} already has an owner")
        _active[key] = control
    try:
        yield control
    finally:
        with _registry_lock:
            del _active[key]
        control.finished.set_result(None)


async def request_cancellation(db: Database, run_id: str) -> bool:
    """Return whether the caller committed cancellation for an unowned run."""
    key = (db.db_path.resolve(), run_id)
    with _registry_lock:
        owner = _active.get(key)
        if owner is None:
            return db.update_run_status(
                run_id, "cancelled", status_detail="Cancelled by user request"
            )

    owner.request_cancel()
    # One disconnected HTTP client must not cancel other callers' waits.
    await asyncio.shield(asyncio.wrap_future(owner.finished))
    return False
