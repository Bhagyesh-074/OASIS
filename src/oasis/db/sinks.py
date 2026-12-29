"""SQLite writers for component records bound to one run."""

from __future__ import annotations

import json
import sqlite3
import struct
from dataclasses import asdict
from typing import TYPE_CHECKING

from oasis.cm.store import MemoryEntry
from oasis.db.models import (
    ConfigMemoryRecord,
    Database,
    DecisionLogRecord,
    InjectedFailureRecord,
    ScoreRecord,
    TerminalWrites,
)
from oasis.rtpm.scores import DuplicateLayerScoreError
from oasis.rtpm.scores import ScoreRecord as LayerScore
from oasis.xai.decision_log import DecisionRecord

if TYPE_CHECKING:
    from oasis.eval.injection.taxonomy import InjectedFailure


class _RunSink:
    def __init__(self, db: Database, run_id: str, *, terminal: TerminalWrites | None = None) -> None:
        if not run_id.strip():
            raise ValueError("A sink requires a run ID")
        self.db = db
        self.run_id = run_id
        self.terminal = terminal

    def check_run(self, run_id: str) -> None:
        if run_id != self.run_id:
            raise ValueError("Record belongs to another run")


class SQLiteDecisionSink(_RunSink):
    def write(self, record: DecisionRecord) -> None:
        self.check_run(record.run_id)
        row = DecisionLogRecord(
            run_id=record.run_id, decision_id=record.decision_id, component=record.component,
            decision=record.decision, inputs_json=record.inputs_json,
            justification=record.justification, created_at=record.created_at,
        )
        if self.terminal is not None and record.component == "CM" and record.decision in ("store_config", "skip_store"):
            if self.terminal.decision is not None:
                raise ValueError("Duplicate terminal memory decision")
            self.terminal.decision = row
        else:
            self.db.insert_decision(row)


class SQLiteScoreSink(_RunSink):
    def write(self, record: LayerScore) -> None:
        try:
            self.db.insert_score(ScoreRecord(**asdict(record)), run_id=self.run_id)
        except sqlite3.IntegrityError as exc:
            if "score.output_id, score.layer" in str(exc):
                raise DuplicateLayerScoreError(f"{record.output_id} already has {record.layer}") from exc
            raise


class SQLiteInjectionSink(_RunSink):
    def write(self, record: InjectedFailure) -> None:
        self.check_run(record.run_id)
        self.db.insert_injected_failure(InjectedFailureRecord(**asdict(record)))


class SQLiteMemoryStore(_RunSink):
    """Bind memory reads to the current run and writes to the source run."""

    def add(self, entry: MemoryEntry) -> None:
        self.check_run(entry.source_run_id)
        row = ConfigMemoryRecord(
            mem_id=entry.mem_id, source_run_id=entry.source_run_id, task_id=entry.task_id,
            domain=entry.domain, statement=entry.statement, embed_model=entry.embed_model,
            embedding=struct.pack(f"<{len(entry.embedding)}f", *entry.embedding),
            complexity_json=entry.complexity_profile, budget_json=entry.budget, config_json=entry.config,
            quality=entry.quality, cost_usd=entry.cost_usd, created_at=entry.created_at,
        )
        if self.terminal is None:
            self.db.insert_config_memory(row, validate_embedding=True)
        elif self.terminal.memory is not None:
            raise ValueError("Duplicate terminal memory entry")
        else:
            self.terminal.memory = row

    def all(self) -> list[MemoryEntry]:
        return [
            MemoryEntry(
                mem_id=row.mem_id, source_run_id=row.source_run_id, task_id=row.task_id,
                domain=row.domain, statement=row.statement, embed_model=row.embed_model,
                embedding=[value for (value,) in struct.iter_unpack("<f", row.embedding)],
                complexity_profile=json.loads(str(row.complexity_json)),
                budget=json.loads(str(row.budget_json)), config=json.loads(str(row.config_json)),
                quality=row.quality, cost_usd=row.cost_usd, created_at=row.created_at,
            )
            for row in self.db.memory_candidates(self.run_id)
        ]

    def clear(self) -> None:
        for row in self.db.memory_candidates(self.run_id):
            self.db.delete_config_memory(source_run_id=row.source_run_id)
