"""AG2 GroupChat with task-boundary replacement and Gateway-backed turns (FR-19)."""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass
from typing import Any, cast

from autogen import Agent, ConversableAgent, GroupChat

from oasis.adapters.base import NOT_SUPPORTED_SIGNAL, AdapterBase, AdapterCapabilities


class GroupChatAgent(ConversableAgent):
    """AG2 speaker with an OASIS model assignment and provider access disabled."""

    def __init__(self, name: str, system_message: str = "", model: str | None = None) -> None:
        super().__init__(
            name=name, system_message=system_message, llm_config=False,
            code_execution_config=False, human_input_mode="NEVER",
        )
        self.model = model


@dataclass
class PendingSwap:
    out_agent: str
    in_agent: str
    handoff: dict[str, Any] | None
    queued_at_turn: int


class CustomSpeakerSelector:
    """Continue the current speaker across phases unless a subtask names another."""

    def __init__(self) -> None:
        self.requested: str | None = None

    def __call__(self, last_speaker: Any, chat: GroupChat) -> Any:
        if self.requested:
            explicit = chat.agent_by_name(self.requested)
            if explicit is not None:
                return explicit
        return last_speaker


class AutoGenRunnable:
    def __init__(self, config: dict[str, Any], agents: list[Agent]) -> None:
        self.config = config
        self.selector = CustomSpeakerSelector()
        self.groupchat = GroupChat(
            agents=agents, messages=[], speaker_selection_method=self.selector,
            max_round=int(config.get("max_round", config.get("max_steps", 10))),
        )
        self.turns_per_task = int(config.get("turns_per_task", 2))
        self.current_turn = 0
        self.is_torn_down = False
        self.active_agent: str | None = None
        self.handoffs: dict[str, Any] = {}
        self.pending_swaps: list[PendingSwap] = []
        self.swap_history: list[dict[str, Any]] = []

    @property
    def roster(self) -> list[str]:
        return list(self.groupchat.agent_names)

    def queue_swap(
        self, out_agent: str, in_agent: str, handoff: dict[str, Any] | None = None,
    ) -> bool:
        if self.is_torn_down or out_agent not in self.roster or not in_agent.strip() or in_agent in self.roster:
            return False
        if any(p.out_agent == out_agent or p.in_agent == in_agent for p in self.pending_swaps):
            return False
        self.pending_swaps.append(PendingSwap(out_agent, in_agent, handoff, self.current_turn))
        return True

    def trigger_boundary(self) -> list[dict[str, Any]]:
        """Replace speakers in place so the native roster retains its slot order."""
        applied = []
        for pending in self.pending_swaps:
            old, new = pending.out_agent, pending.in_agent
            handoff = pending.handoff or {}
            speaker = GroupChatAgent(
                name=new,
                system_message=handoff.get("system_prompt", f"Replacement agent for {old}"),
                model=handoff.get("model"),
            )
            chat = self.groupchat
            chat.agents[self.roster.index(old)] = speaker
            # AG2 caches the default fully connected transitions at construction.
            # The AG2 annotation says str, but its runtime keys are Agent instances.
            transitions = cast(dict[Agent, list[Agent]], chat.allowed_speaker_transitions_dict)
            transitions.clear()
            transitions.update({agent: list(chat.agents) for agent in chat.agents})
            if self.active_agent == old:
                self.active_agent = new
            if pending.handoff is not None:
                self.handoffs[new] = pending.handoff
            applied.append({
                "out_agent": old, "in_agent": new, "handoff": pending.handoff,
                "applied_at": "task_boundary", "queued_at_turn": pending.queued_at_turn,
            })
        self.pending_swaps.clear()
        self.swap_history.extend(applied)
        return applied

    def teardown(self) -> None:
        self.is_torn_down = True
        self.groupchat.messages.clear()
        self.pending_swaps.clear()
        self.handoffs.clear()


class AutoGenAdapter(AdapterBase):
    """Use AG2 for speaker selection and message storage, yielding between turns."""

    def __init__(self) -> None:
        self._active_runnables: list[AutoGenRunnable] = []

    def build(self, config: dict[str, Any]) -> AutoGenRunnable:
        roles = config.get("roles") or config.get("agents") or ["agent_1", "agent_2"]
        agents: list[Agent] = []
        for role in roles:
            spec = role if isinstance(role, dict) else {"role": str(role)}
            name = spec.get("name") or spec["role"]
            agents.append(GroupChatAgent(
                name, spec.get("system_message", f"Role: {name}"), spec.get("model", config.get("model")),
            ))
        runnable = AutoGenRunnable(config, agents)
        self._active_runnables.append(runnable)
        return runnable

    @staticmethod
    def _phases(runnable: AutoGenRunnable, task: str | dict[str, Any]) -> Generator[tuple[Any, int, int | None], None, None]:
        if isinstance(task, dict):
            subtasks = task.get("subtasks") or task.get("tasks") or task.get("steps") or [task.get("task", "task_1")]
            turns = int(task.get("turns_per_subtask") or task.get("turns_per_task") or runnable.turns_per_task)
            for subtask in subtasks:
                yield subtask, turns, None
        elif "\n---\n" in task and "turns_per_role" not in runnable.config:
            for subtask in task.split("\n---\n"):
                if subtask.strip():
                    yield subtask.strip(), runnable.turns_per_task, None
        elif "turns_per_role" in runnable.config:
            # Each role gets its full allocation, with a boundary after each monitoring window.
            turns = int(runnable.config["turns_per_role"])
            window = int(runnable.config.get("boundary_interval", turns))
            if window < 1:
                raise ValueError("Boundary interval must be positive")
            for index in range(len(runnable.roster)):
                for start in range(0, turns, window):
                    yield None, min(window, turns - start), index
        else:
            for index in range(int(runnable.config.get("num_phases", 2))):
                yield f"{task}_phase_{index + 1}", runnable.turns_per_task, None

    def run(self, runnable: Any, task: str | dict[str, Any]) -> Generator[dict[str, Any], None, None]:
        if not isinstance(runnable, AutoGenRunnable):
            raise TypeError(f"Expected AutoGenRunnable, got {type(runnable)}")
        if runnable.is_torn_down:
            raise RuntimeError("Cannot run a torn down AutoGenRunnable")
        chat = runnable.groupchat
        for phase, (subtask, turns, slot) in enumerate(self._phases(runnable, task), 1):
            if phase > 1 or runnable.current_turn:
                for applied in runnable.trigger_boundary():
                    yield {"type": "boundary_swap", **applied}
            if runnable.is_torn_down:
                return
            requested = subtask.get("agent") if isinstance(subtask, dict) else None
            if slot is not None:
                requested = chat.agents[slot].name
            runnable.selector.requested = requested
            previous = chat.agent_by_name(runnable.active_agent) if runnable.active_agent else None
            previous = previous or chat.agents[0]
            for index in range(turns):
                if runnable.is_torn_down:
                    return
                if not isinstance(previous, ConversableAgent):
                    raise TypeError("Expected an AG2 conversational speaker")
                speaker = chat.select_speaker(previous, previous)
                previous = speaker
                runnable.active_agent = speaker.name
                complete_turn = runnable.config.get("complete_turn")
                if complete_turn is None:
                    output = {"content": f"[{speaker.name}] Turn reply for: {subtask}"}
                else:
                    handoff = runnable.handoffs.get(speaker.name)
                    output = (
                        complete_turn(speaker.name, subtask, handoff=handoff)
                        if handoff is not None else complete_turn(speaker.name, subtask)
                    )
                chat.append({"role": "assistant", "content": output["content"]}, speaker)
                runnable.current_turn += 1
                yield {
                    "agent": speaker.name, **output, "task": subtask, "turn": runnable.current_turn,
                    "turn_in_phase": index + 1, "phase": phase,
                }

    def swap(
        self, runnable: Any, out_agent: str, in_agent: str, handoff: dict[str, Any] | None = None,
    ) -> bool:
        if not isinstance(runnable, AutoGenRunnable):
            return NOT_SUPPORTED_SIGNAL
        return runnable.queue_swap(out_agent, in_agent, handoff)

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(mid_run_swap=False, boundary_swap=True)

    def teardown(self) -> None:
        for runnable in self._active_runnables:
            runnable.teardown()
        self._active_runnables.clear()


__all__ = [
    "AutoGenAdapter", "AutoGenRunnable", "CustomSpeakerSelector", "GroupChat", "GroupChatAgent", "PendingSwap",
]
