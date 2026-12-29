"""Native LangGraph execution with a checkpoint at each routing and output boundary."""

from __future__ import annotations

from collections.abc import Generator, Hashable
from dataclasses import dataclass
from typing import Any, cast
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context
from typing_extensions import TypedDict

from oasis.adapters.base import AdapterBase, AdapterCapabilities


class GraphState(TypedDict):
    task: str | dict[str, Any]
    messages: list[dict[str, Any]]
    routes: dict[str, str]
    handoffs: dict[str, dict[str, Any]]
    accumulated_data: list[str]
    step_count: int
    status: str
    last_swap: dict[str, Any] | None


@dataclass
class LangGraphAgentNode:
    """A replaceable agent bound to a stable graph role."""

    name: str
    role: str
    system_prompt: str = ""
    model: str | None = None

    def execute(self, state: GraphState) -> dict[str, Any]:
        """Provide deterministic output for standalone adapter contract checks."""
        handoff = state["handoffs"].get(self.name)
        content = (
            f"[{self.name}] Turn {state['step_count'] + 1} output building on "
            f"{len(state['messages'])} prior messages."
        )
        if handoff:
            context = handoff.get("context") or handoff.get("summary") or handoff
            content += f" [Handoff context: {context}]"
        return {"content": content}


class SupervisorNode:
    """Route each role's allocated turns using the checkpointed active roster."""

    def __init__(self, routes: dict[str, str], turns_per_role: int) -> None:
        self.route_table = routes
        self.agent_roles = list(routes)
        self.turns_per_role = turns_per_role

    def execute(self, state: GraphState) -> dict[str, Any]:
        step = state["step_count"] + 1
        role = self.agent_roles[state["step_count"] // (2 * self.turns_per_role)]
        target = state["routes"][role]
        message = {
            "agent": "supervisor", "role": "supervisor", "step": step,
            "content": f"[supervisor] Step {step}: routing to '{target}'.",
            "target": target, "slot": role,
        }
        return {"messages": [*state["messages"], message], "step_count": step}

    @staticmethod
    def route(state: GraphState) -> str:
        return str(state["messages"][-1]["slot"])


class LangGraphRun:
    """Own one compiled graph and its private in-memory checkpoint thread.

    The adapter resumes the same graph after each yield. Only the graph selects
    the next node. A swap updates the active ID for a slot in that checkpoint.
    """

    def __init__(self, nodes: dict[str, LangGraphAgentNode], config: dict[str, Any]) -> None:
        self.nodes = nodes
        self.config = config
        self.is_running = False
        self.is_torn_down = False
        self.swap_history: list[dict[str, Any]] = []
        routes = {node.role: node.name for node in nodes.values()}
        turns = int(config.get("turns_per_role", 1))
        self.supervisor = SupervisorNode(routes, turns)
        self.state: GraphState = {
            "task": "", "messages": [], "routes": routes, "handoffs": {},
            "accumulated_data": [], "step_count": 0, "status": "ready", "last_swap": None,
        }
        self.thread_id = str(uuid4())
        self.run_config: RunnableConfig = {"configurable": {"thread_id": self.thread_id}}
        self.checkpoints = InMemorySaver()
        builder = StateGraph(GraphState)
        builder.add_node("supervisor", self.supervisor.execute)
        builder.add_edge(START, "supervisor")
        # Keep user-provided role labels independent of LangGraph's reserved node names.
        slots: dict[Hashable, str] = {role: f"slot_{index}" for index, role in enumerate(routes)}
        builder.add_conditional_edges("supervisor", self.supervisor.route, slots)
        for node_id in slots.values():
            builder.add_node(node_id, self._agent_turn)
            builder.add_conditional_edges(node_id, self._after_turn, [END, "supervisor"])
        self.graph = builder.compile(checkpointer=self.checkpoints, interrupt_after="*")

    @property
    def step_count(self) -> int:
        return self.state["step_count"]

    @staticmethod
    def _after_turn(state: GraphState) -> str:
        return END if state["status"] == "completed" else "supervisor"

    def _agent_turn(self, state: GraphState) -> dict[str, Any]:
        role = state["messages"][-1]["slot"]
        agent_id = state["routes"][role]
        step = state["step_count"] + 1
        complete_turn = self.config.get("complete_turn")
        if complete_turn is None:
            output = self.nodes[agent_id].execute(state)
        else:
            kwargs: dict[str, Any] = {}
            if agent_id in state["handoffs"]:
                kwargs["handoff"] = state["handoffs"][agent_id]
            if self.config.get("pass_history"):
                kwargs["history"] = [
                    (message["role"], message["content"])
                    for message in state["messages"] if message["agent"] != "supervisor"
                ]
            output = complete_turn(agent_id, **kwargs)
        message = {**output, "agent": agent_id, "role": role, "step": step}
        total_steps = 2 * len(state["routes"]) * self.supervisor.turns_per_role
        return {
            "messages": [*state["messages"], message],
            "accumulated_data": [*state["accumulated_data"], f"data_from_{agent_id}_at_step_{step}"],
            "step_count": step,
            "status": "completed" if step >= total_steps else "running",
        }

    def swap(
        self, out_agent: str, in_agent: str, handoff: dict[str, Any] | None = None,
    ) -> bool:
        if self.is_torn_down or out_agent not in self.state["routes"].values():
            return False
        if not in_agent.strip() or in_agent in self.nodes or in_agent == "supervisor":
            return False
        role = self.nodes[out_agent].role
        routes = {**self.state["routes"], role: in_agent}
        handoffs = dict(self.state["handoffs"])
        if handoff is not None:
            handoffs[in_agent] = handoff
        record = {
            "out_agent": out_agent, "in_agent": in_agent, "handoff": handoff,
            "at_step": self.step_count, "pre_swap_message_count": len(self.state["messages"]),
        }
        updates = {"routes": routes, "handoffs": handoffs, "last_swap": record}
        if self.step_count:
            with tracing_context(enabled=False):
                self.graph.update_state(self.run_config, updates)
                self.state = cast(GraphState, self.graph.get_state(self.run_config).values)
        else:
            self.state.update({"routes": routes, "handoffs": handoffs, "last_swap": record})
        self.nodes[in_agent] = LangGraphAgentNode(name=in_agent, role=role)
        self.supervisor.route_table = self.state["routes"]
        self.swap_history.append(record)
        return True

    def stream(
        self, task: str | dict[str, Any], max_steps: int = 20,
    ) -> Generator[dict[str, Any], None, None]:
        if self.is_torn_down or self.is_running:
            raise RuntimeError("Graph is already running or torn down")
        if self.state["status"] == "completed" or self.supervisor.turns_per_role <= 0:
            return
        self.is_running = True
        try:
            initial: GraphState | None = None
            if self.step_count == 0:
                self.state.update({"task": task, "status": "running"})
                initial = self.state
            while self.step_count < max_steps and not self.is_torn_down:
                # Keep the tracing context local to each next() call, which can
                # run on a different executor thread on every resume.
                with tracing_context(enabled=False):
                    self.graph.invoke(initial, self.run_config, durability="sync")
                    snapshot = self.graph.get_state(self.run_config)
                initial = None
                self.state = cast(GraphState, snapshot.values)
                message = self.state["messages"][-1]
                yield {**message, "node": message["agent"], "state": dict(self.state)}
                if not snapshot.next:
                    break
        finally:
            self.is_running = False

    def teardown(self) -> None:
        self.is_torn_down = True
        self.is_running = False
        self.checkpoints.delete_thread(self.thread_id)


# Preserve the original adapter import for clients inspecting the run handle.
CompiledStateGraph = LangGraphRun


class LangGraphAdapter(AdapterBase):
    """Build and supervise one native LangGraph per OASIS run."""

    def __init__(self) -> None:
        self._active_runnables: list[LangGraphRun] = []

    def build(self, config: dict[str, Any]) -> LangGraphRun:
        raw_roles = config.get("roles") or config.get("agents") or ["agent_1", "agent_2"]
        nodes: dict[str, LangGraphAgentNode] = {}
        roles: set[str] = set()
        for entry in raw_roles:
            spec = entry if isinstance(entry, dict) else {"role": str(entry)}
            role = spec.get("role") or spec.get("name", "unknown_role")
            name = spec.get("name") or role
            if role in roles or name in nodes or name == "supervisor":
                raise ValueError("Each role and agent ID must be unique and supervisor is reserved")
            roles.add(role)
            nodes[name] = LangGraphAgentNode(
                name=name, role=role, system_prompt=spec.get("system_message", f"Role: {role}"),
                model=spec.get("model", config.get("model")),
            )
        runnable = LangGraphRun(nodes, config)
        self._active_runnables.append(runnable)
        return runnable

    def run(
        self, runnable: Any, task: str | dict[str, Any],
    ) -> Generator[dict[str, Any], None, None]:
        if not isinstance(runnable, LangGraphRun):
            raise TypeError(f"Expected LangGraphRun, got {type(runnable)}")
        yield from runnable.stream(task, max_steps=int(runnable.config.get("max_steps", 20)))

    def swap(
        self, runnable: Any, out_agent: str, in_agent: str, handoff: dict[str, Any] | None = None,
    ) -> bool:
        if not isinstance(runnable, LangGraphRun):
            return False
        return runnable.swap(out_agent, in_agent, handoff)

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(mid_run_swap=True, boundary_swap=True)

    def teardown(self) -> None:
        for runnable in self._active_runnables:
            runnable.teardown()
        self._active_runnables.clear()


__all__ = [
    "CompiledStateGraph", "LangGraphAdapter", "LangGraphAgentNode", "LangGraphRun", "StateGraph", "SupervisorNode",
]
