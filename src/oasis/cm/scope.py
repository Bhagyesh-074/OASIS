"""Memory access policy for one position in a recorded experiment."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class MemoryScope(BaseModel):
    """An isolated session with an optional fixed task order and additional exclusions."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)
    session_id: str = Field(min_length=1)
    position: int = Field(default=0, ge=0, strict=True)
    condition: Literal["cold", "warm"] = "warm"
    task_order: tuple[str, ...] = ()
    forbidden_task_ids: tuple[str, ...] = ()
    forbidden_run_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def check_order(self) -> Self:
        if any(not value for value in (*self.task_order, *self.forbidden_task_ids, *self.forbidden_run_ids)):
            raise ValueError("Memory scope IDs must be nonblank")
        if len(set(self.task_order)) != len(self.task_order):
            raise ValueError("Memory task order must be unique")
        if self.task_order and self.position >= len(self.task_order):
            raise ValueError("Memory position falls outside the task order")
        return self

    def permits_task(self, task_id: str, run_id: str) -> bool:
        return (
            task_id not in self.forbidden_task_ids and run_id not in self.forbidden_run_ids
            and (not self.task_order or self.task_order[self.position] == task_id)
        )

    def permits_source(self, source: MemoryScope, task_id: str, run_id: str) -> bool:
        return (
            self.condition == source.condition == "warm"
            and self.session_id == source.session_id
            and source.position < self.position
            and self.task_order == source.task_order
            and source.permits_task(task_id, run_id)
            and task_id not in self.forbidden_task_ids
            and run_id not in self.forbidden_run_ids
        )
