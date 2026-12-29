"""Minimal extension for the shared adapter contract and NFR-7 isolation check."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

from oasis.adapters.base import AdapterBase, AdapterCapabilities


class DummyIsolatedAdapter(AdapterBase):
    """Route turns through a mutable speaker slot owned by each runnable."""

    def __init__(self) -> None:
        self.is_torn_down = False

    def build(self, config: dict[str, Any]) -> dict[str, Any]:
        return {"agent": config["roles"][0], "config": config, "handoff": None}

    def run(self, runnable: Any, task: str) -> Generator[dict[str, Any], None, None]:
        config = runnable["config"]
        for _ in range(config.get("turns_per_role", 1)):
            if self.is_torn_down:
                raise RuntimeError("Adapter has been torn down")
            agent = runnable["agent"]
            complete_turn = config.get("complete_turn")
            output = (
                complete_turn(agent, handoff=runnable["handoff"])
                if complete_turn else {"content": f"Dummy output for task: {task}"}
            )
            yield {"agent": agent, **output}

    def swap(
        self, runnable: Any, out_agent: str, in_agent: str, handoff: dict[str, Any] | None = None,
    ) -> bool:
        if self.is_torn_down or runnable is None or runnable["agent"] != out_agent:
            return False
        runnable.update(agent=in_agent, handoff=handoff)
        return True

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(mid_run_swap=True, boundary_swap=True)

    def teardown(self) -> None:
        self.is_torn_down = True
