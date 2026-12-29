"""Durable spend admission and settlement shared by every worker using one SQLite file."""

from __future__ import annotations

import json
import math
import os
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from oasis.db.models import Database

SCALE = 1_000_000_000


def _units(amount: float, *, limit: bool = False) -> int:
    if isinstance(amount, bool) or not math.isfinite(amount) or amount < 0:
        raise ValueError("Spend must be finite and nonnegative")
    rounding = ROUND_FLOOR if limit else ROUND_CEILING
    units = int((Decimal(str(amount)) * SCALE).to_integral_value(rounding=rounding))
    if units > 2**63 - 1 or (limit and not units):
        raise ValueError("Spend is outside the supported range")
    return units


@dataclass(frozen=True)
class Spend:
    actual: int
    held: int
    ceiling: int
    run_used: int

    @property
    def blocked(self) -> bool:
        return self.actual + self.held >= self.ceiling


class SpendLedger:
    """Reserve before dispatch and retain exposure until the provider outcome is known."""

    def __init__(self, db: Database, ceiling_usd: float = 250.0) -> None:
        self.db = db
        configured = float(os.environ.get("OASIS_SPEND_CEILING_USD", ceiling_usd))
        self.limit = min(_units(ceiling_usd, limit=True), _units(configured, limit=True))
        self.per_run = _units(float(os.environ.get("OASIS_PER_RUN_MAX_COST_USD", "2")), limit=True)
        self.multiplier = Decimal(os.environ.get("OASIS_SPEND_KILL_MULTIPLIER", "1.2"))
        if not self.multiplier.is_finite() or not 1 < self.multiplier <= Decimal("1.2"):
            raise ValueError("Kill multiplier must be greater than 1 and at most 1.2")

    def _snapshot(self, conn: sqlite3.Connection, run_id: str = "") -> Spend:
        limit = conn.execute("SELECT ceiling_nusd FROM spend_limit WHERE singleton = 1").fetchone()
        ceiling = min(self.limit, limit[0]) if limit else self.limit
        # Historical totals and the new ledger can cover the same calls. Count each run once.
        rows = conn.execute("""
            SELECT r.run_id, r.total_cost_usd, COALESCE(s.actual, 0), COALESCE(s.held, 0)
            FROM run r LEFT JOIN (
                SELECT run_id, SUM(actual_nusd) AS actual,
                       SUM(CASE WHEN status IN ('reserved','dispatching','uncertain') THEN reserved_nusd ELSE 0 END) AS held
                FROM spend_reservation GROUP BY run_id
            ) s ON s.run_id = r.run_id WHERE r.mode = 'live'
        """)
        actual = held = run_used = 0
        for key, total, settled, pending in rows:
            charged = max(_units(total or 0), settled)
            actual += charged
            held += pending
            if key == run_id:
                run_used = charged + pending
        return Spend(actual, held, ceiling, run_used)

    def _emergency(self, spend: Spend) -> None:
        if spend.actual >= spend.ceiling * self.multiplier:
            os._exit(70)

    def snapshot(self) -> Spend:
        with self.db.get_connection() as conn:
            conn.execute("BEGIN")
            spend = self._snapshot(conn)
        self._emergency(spend)
        return spend

    def reserve(self, request: dict[str, Any], cost: float, run_limit: float) -> str | None:
        """Return a refusal reason or commit a unique hold under a database write lock."""
        amount = _units(cost)
        run_id = request["run_id"]
        with self.db.get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            run = conn.execute("SELECT status, mode, budget_json FROM run WHERE run_id = ?", (run_id,)).fetchone()
            if not run or (run["status"], run["mode"]) != ("running", "live"):
                return "Spend requires an active live run."
            conn.execute("""
                INSERT INTO spend_limit VALUES (1, ?)
                ON CONFLICT(singleton) DO UPDATE SET ceiling_nusd = min(ceiling_nusd, excluded.ceiling_nusd)
            """, (self.limit,))
            spend = self._snapshot(conn, run_id)
            if spend.actual >= spend.ceiling * self.multiplier:
                conn.commit()
                self._emergency(spend)
            if spend.blocked or spend.actual + spend.held + amount > spend.ceiling:
                return "Global spend ceiling reached or insufficient unreserved capacity."
            budget = json.loads(run["budget_json"])
            cap = min(run_limit, budget["max_cost_usd"])
            if not cap or spend.run_used + amount > min(self.per_run, _units(cap, limit=True)):
                return "The run has insufficient unreserved cost capacity."
            attempts = conn.execute(
                "SELECT COUNT(*) FROM spend_reservation WHERE run_id = ? AND status != 'cancelled'", (run_id,),
            ).fetchone()[0]
            if attempts >= budget["max_calls"]:
                return "The run has exhausted its provider call limit."
            retry = request.get("retry_of_call_id")
            if retry and not conn.execute("""
                SELECT 1 FROM spend_reservation WHERE call_id = ? AND run_id = ?
                AND status IN ('uncertain','released')
            """, (retry, run_id)).fetchone():
                raise ValueError("Retry requires a failed call from the same run")
            conn.execute("""
                INSERT INTO spend_reservation
                  (call_id, run_id, retry_of_call_id, purpose, reserved_nusd, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'reserved', ?)
            """, (request["call_id"], run_id, retry, request["purpose"], amount, datetime.now(UTC).isoformat()))
        return None

    def claim(self, request: dict[str, Any]) -> None:
        """Consume a live dispatch authorization exactly once."""
        with self.db.get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            changed = conn.execute("""
                UPDATE spend_reservation SET status = 'dispatching'
                WHERE call_id = ? AND run_id = ? AND status = 'reserved' AND reserved_nusd >= ?
                AND EXISTS (SELECT 1 FROM run WHERE run_id = ? AND status = 'running' AND mode = 'live')
            """, (request["call_id"], request["run_id"], _units(request["projected_cost_usd"]), request["run_id"]))
            if changed.rowcount != 1:
                raise RuntimeError("Live dispatch requires an unused, funded reservation")

    def resolve(
        self, call_id: str, status: Literal["cancelled", "released", "uncertain", "settled"], cost: float | None = None,
    ) -> None:
        if (status == "settled") != (cost is not None):
            raise ValueError("Only settled calls have an actual cost")
        actual = _units(cost) if cost is not None else None
        with self.db.get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            changed = conn.execute("""
                UPDATE spend_reservation SET status = ?, actual_nusd = ?, resolved_at = ?
                WHERE call_id = ? AND status IN ('reserved','dispatching')
            """, (status, actual, datetime.now(UTC).isoformat(), call_id))
            if changed.rowcount != 1:
                raise ValueError("Expected an outstanding spend reservation")
            spend = self._snapshot(conn)
        self._emergency(spend)
