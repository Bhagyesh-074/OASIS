"""Run-owned productive turn configuration and confirmed agent transitions."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import ulid

from oasis.db.models import (
    AgentInstanceRecord,
    AgentOutputRecord,
    InjectedFailureRecord,
    ReplacementEventRecord,
)
from oasis.eval.injection.injector import Injector
from oasis.gateway.litellm_hooks import validate_model_pinning
from oasis.opportunities import Opportunity
from oasis.replacement.events import ReplacementEvent
from oasis.replacement.templates import AgentTemplate

if TYPE_CHECKING:
    from oasis.eval.runner import RunContext


class TurnSession:
    """Resolve framework node IDs to active instances while preserving slot history."""

    def __init__(
        self, context: RunContext, agents: list[AgentInstanceRecord], roles: list[dict[str, Any]],
        *,
        injector: Injector | None = None,
        substitution_pool: Sequence[str] = (),
    ) -> None:
        self.context = context
        self.active = {agent.agent_id: agent for agent in agents}
        self.prompts = {role["role"]: role.get("system_prompt") for role in roles}
        self.history: list[tuple[str, str]] = []
        self.last_output: AgentOutputRecord | None = None
        self.injector = injector
        self.substitution_pool = tuple(substitution_pool)

    def build(
        self, turns_per_role: int, *, boundary_interval: int = 1,
    ) -> Any:
        """Give the framework a stable slot and a distinct active node for each role."""
        roles = [
            {"name": agent.agent_id, "role": agent.role, "model": agent.model,
             "system_message": self._prompt(agent)}
            for agent in self.active.values()
        ]
        return self.context.adapter.build({
            "roles": roles, "topology": "hub_and_spoke", "complete_turn": self.complete_turn,
            "boundary_interval": boundary_interval,
            "pass_history": True, "turns_per_role": turns_per_role,
            "max_steps": max(20, 2 * turns_per_role * len(roles)),
        })

    def activate(self, event: ReplacementEvent, template: AgentTemplate) -> None:
        """Apply a confirmed framework transition before the next productive turn."""
        ctx = self.context
        ctx.control.check_dispatch()
        previous = self.active.get(event.out_agent_id)
        boundary = event.swap_mode == "boundary"
        if (
            event.run_id != ctx.run.run_id or event.outcome != "executed"
            or previous is None or not event.in_agent_id or event.in_agent_id in self.active
            or event.template_id != template.template_id or (not boundary and event.step != len(self.history))
            or self.last_output is None or (not boundary and self.last_output.output_id != event.output_id)
            or self.last_output.agent_id != event.out_agent_id
        ):
            raise ValueError("Replacement does not match the active turn")
        validate_model_pinning(template.model)
        if not template.system_prompt or not template.system_prompt.strip():
            raise ValueError("Replacement requires a system prompt")
        successor = AgentInstanceRecord(
            agent_id=event.in_agent_id, run_id=ctx.run.run_id, role=previous.role,
            role_slot=previous.role_slot, template_id=template.template_id, model=template.model,
            temperature=template.temperature, active_from_step=len(self.history) + 1,
            replaces_agent_id=previous.agent_id,
        )
        ctx.scores.db.replace_agent_instance(successor, event=ReplacementEventRecord.model_validate(event))
        del self.active[previous.agent_id]
        self.active[successor.agent_id] = successor
        self.prompts[previous.role] = template.system_prompt

    def _prompt(self, agent: AgentInstanceRecord) -> str:
        role = agent.role
        prompt = self.prompts[role] or "Work on the task and use prior agent output where helpful."
        return f"You are the {role} agent. {prompt}"

    def final_config(self) -> dict[str, Any]:
        """Preserve the original slot order and the effective prompt of each active agent."""
        by_role = {agent.role: agent for agent in self.active.values()}
        roles = []
        for role in self.prompts:
            agent = by_role[role]
            roles.append({
                "role": role, "role_slot": agent.role_slot, "agent_id": agent.agent_id,
                "template_id": agent.template_id, "model": agent.model, "temperature": agent.temperature,
                "system_prompt": self._prompt(agent),
            })
        return {"topology": "hub_and_spoke", "team_size": len(roles), "roles": roles}

    def next_opportunity(self, agent: AgentInstanceRecord) -> Opportunity:
        """Count committed turns in this slot, including turns by its predecessor."""
        role = agent.role_slot or agent.role
        ordinal = 1 + sum(name == role for name, _ in self.history)
        return Opportunity(self.context.run.seed, self.context.task.task_id, role, ordinal)

    def complete_turn(
        self, agent_id: str, subtask: str | None = None, *, handoff: dict[str, Any] | None = None,
        history: list[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        ctx = self.context
        ctx.control.check_dispatch()
        agent = self.active.get(agent_id)
        if agent is None:
            raise RuntimeError("Framework requested an inactive agent")
        prompt = self._prompt(agent)
        user_content = f"Task:\n{ctx.task.statement}"
        if subtask:
            user_content += f"\n\nCurrent subtask:\n{subtask}"
        prior = self.history if history is None else history
        if prior:
            transcript = "\n".join(f"{name}: {content}" for name, content in prior)
            user_content += f"\n\nPrior agent outputs:\n{transcript}"
        if handoff:
            summary = handoff.get("summary")
            if summary:
                user_content += f"\n\nHandoff:\n{summary}"
            if handoff.get("context") is not None:
                user_content += "\n" + json.dumps(handoff["context"], sort_keys=True, ensure_ascii=False)
        opportunity = self.next_opportunity(agent)
        response = ctx.gateway.call(
            model=agent.model, temperature=agent.temperature, agent_id=agent_id,
            messages=[{"role": "system", "content": prompt}, {"role": "user", "content": user_content}],
            seed=opportunity.provider_seed("productive"),
        )
        return {
            "agent_id": agent_id, "role_slot": agent.role_slot, "role_context": prompt, "opportunity": opportunity,
            "call_id": response["_accounting"]["call_id"], "content": response.get("content", ""),
            "accounting": response["_accounting"], "prompt_sha": response["_prompt_sha"],
        }

    def persist(self, event: dict[str, Any]) -> AgentOutputRecord:
        """Save the yielded productive message once before the next framework turn."""
        agent_id = event["agent_id"]
        active = self.active.get(agent_id)
        if active is None or agent_id != event["agent"] or event["role_slot"] != active.role_slot:
            raise RuntimeError("Unexpected agent or role slot for the yielded output")
        accounting = event["accounting"]
        if accounting["purpose"] != "productive" or accounting["call_id"] != event["call_id"]:
            raise RuntimeError("Expected a productive call for the yielded output")
        raw_content = event["content"]
        output_id = str(ulid.ULID())
        step = len(self.history) + 1
        visible_content = raw_content
        ground_truth = None
        if self.injector is not None:
            opportunity = event.get("opportunity") or self.next_opportunity(active)
            # Injector stages to its own sink; persist visible text first so FK/trigger holds.
            injected = self.injector.maybe_inject(
                raw_content,
                opportunity=opportunity,
                run_id=self.context.run.run_id,
                agent_id=agent_id,
                step=step,
                substitution_pool=self.substitution_pool,
                output_id=output_id,
            )
            visible_content = injected.text
            ground_truth = injected.record
        output = AgentOutputRecord(
            output_id=output_id,
            run_id=self.context.run.run_id, agent_id=agent_id, step=step,
            content=visible_content, content_sha=hashlib.sha256(visible_content.encode("utf-8")).hexdigest(),
            prompt_sha=event["prompt_sha"], call_id=event["call_id"],
            tokens_in=accounting["tokens_in"], tokens_out=accounting["tokens_out"],
            cost_usd=accounting["cost_usd"], latency_ms=round(accounting["latency_ms"]),
        )
        if ground_truth is not None:
            self.context.injections.check_run(ground_truth.run_id)
            inj_row = InjectedFailureRecord(**asdict(ground_truth))
            self.context.scores.db.insert_output_with_injection(output, inj_row)
        else:
            self.context.scores.db.insert_agent_output(output)
        self.history.append((active.role_slot or active.role, visible_content))
        self.last_output = output
        return output
