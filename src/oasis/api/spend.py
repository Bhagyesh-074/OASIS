"""Shared preflight for run, benchmark and plan requests."""

from fastapi import HTTPException

from oasis.db.models import Database
from oasis.db.spend import SpendLedger
from oasis.gateway.live import LiveSettings


def require_capacity(db: Database, mode: str = "replay") -> None:
    try:
        blocked = SpendLedger(db).snapshot().blocked
        if mode == "live" and not blocked:
            LiveSettings.load()
    except (RuntimeError, ValueError, ArithmeticError) as exc:
        raise HTTPException(
            status_code=503, detail={"code": "live_configuration_required", "message": "Check provider and spend settings."},
        ) from exc
    if blocked:
        raise HTTPException(
            status_code=429,
            detail={"code": "global_spend_limit", "message": "Global API spend ceiling reached or reserved."},
        )
