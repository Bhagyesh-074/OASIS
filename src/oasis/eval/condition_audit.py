"""Reject completed comparison cells that disagree with their declared mechanisms."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from oasis.db.models import AgentOutputRecord, Database, RunRecord
from oasis.eval.study_design import ARMS, DESIGN, Arm
from oasis.rtpm.config import load_rtpm_config


def _audit_flags(outputs: list[AgentOutputRecord], decisions: dict[str, list[dict[str, Any]]]) -> None:
    """A missing flag also hides its replacement opportunity, so verify episode starts."""
    config = load_rtpm_config()
    scores = {row["output_id"]: row["composite"] for row in decisions["monitor_scored"]}
    streaks: Counter[str] = Counter()
    expected = []
    for output in outputs:
        if scores[output.output_id] < config.flag_threshold:
            streaks[output.agent_id] += 1
            if streaks[output.agent_id] == config.window_size:
                expected.append(output.output_id)
        else:
            streaks[output.agent_id] = 0
    if expected != [row["output_id"] for row in decisions.get("flag_agent", [])]:
        raise ValueError("Missing or unexpected sustained breach decision")


_ORACLE_ARM = Arm(sizing=False, adaptation=False, monitoring=False, replacement=False)


def audit_condition(db: Database, run: RunRecord, *, calls: int) -> None:
    """Check the persisted execution before a comparison can contribute quality or memory."""
    arm = _ORACLE_ARM if run.arm == "oracle" else ARMS[run.arm]
    run_id = run.run_id
    team = db.get_team_config(run_id)
    agents = db.get_agent_instances(run_id)
    outputs = db.get_agent_outputs(run_id)
    scores = db.get_scores_for_run(run_id)
    events = db.get_budget_events(run_id)
    swaps = db.get_replacement_events(run_id)
    decisions = db.get_decisions(run_id)
    by_name: dict[str, list[dict[str, Any]]] = {}
    for row in decisions:
        inputs = json.loads(row.inputs_json) if isinstance(row.inputs_json, str) else row.inputs_json
        by_name.setdefault(row.decision, []).append(inputs)

    if team is None or not agents or not outputs:
        raise ValueError("Missing team or productive outputs")
    if run.manifest.get("mechanisms") != arm.model_dump():
        raise ValueError("Manifest mechanism mismatch")
    initial = [agent for agent in agents if agent.replaces_agent_id is None]
    if len(initial) != team.team_size:
        raise ValueError("Incorrect initial team size")
    if run.arm == "captainagent":
        roster = by_name.get("captain_team", [])
        if (
            run.framework != "autogen" or team.topology != "ag2_captainagent" or len(roster) != 1
            or roster[0].get("experts") != [agent.role for agent in initial if agent.role != "captain"]
            or team.team_size < 3 or outputs[-1].agent_id != initial[0].agent_id or initial[0].role != "captain"
        ):
            raise ValueError("Missing native CaptainAgent delegation")
    elif "captain_team" in by_name or team.topology != "hub_and_spoke":
        raise ValueError("Unexpected baseline or topology")

    estimates = by_name.get("estimate_mvts", [])
    if run.arm == "oracle":
        if estimates or team.origin != "oracle" or any(row.component == "TCE" for row in decisions):
            raise ValueError("Forbidden sizing decision")
        if run.oracle_k is None or team.team_size != run.oracle_k:
            raise ValueError("Unexpected oracle team size")
    elif arm.sizing:
        if team.origin == "memory":
            if estimates or not team.memory_mem_id or "retrieve_seed_hit" not in by_name:
                raise ValueError("Missing memory provenance")
        elif team.origin != "estimator" or len(estimates) != 1 or team.mvts_proposed is None:
            raise ValueError("Missing sizing decision")
        elif estimates[0].get("mvts") != team.mvts_proposed or estimates[0].get("fallback_used"):
            raise ValueError("Invalid sizing decision or planner fallback")
    elif estimates or team.origin != "baseline" or any(row.component == "TCE" for row in decisions):
        raise ValueError("Forbidden sizing decision")
    if run.arm not in ("captainagent", "oracle") and not arm.sizing:
        expected = 1 if run.arm == "single_agent" else DESIGN.fixed_team_size
        if team.team_size != expected - len(by_name.get("reduce_merge", [])):
            raise ValueError("Unexpected fixed team size")
    if run.manifest.get("use_memory") and not {"retrieve_miss", "retrieve_seed_hit"}.intersection(by_name):
        raise ValueError("Missing memory lookup")
    if (not run.memory_scope or run.memory_scope.condition == "cold") and (
        team.origin == "memory" or "retrieve_seed_hit" in by_name or "store_config" in by_name
    ):
        raise ValueError("Forbidden memory reuse")

    if arm.adaptation and len(by_name.get("preflight_fit", [])) != 1:
        raise ValueError("Missing preflight budget decision")
    if not arm.adaptation and (
        any(name.startswith("reduce_") for name in by_name) or "preflight_fit" in by_name
        or any(event.action in ("downgrade", "truncate") for event in events)
    ):
        raise ValueError("Forbidden budget adaptation")

    admitted = {row["call_id"]: row for name, entries in by_name.items() if name.startswith("admit_") for row in entries}
    if len(events) != calls or len(admitted) != calls or {event.call_id for event in events} != admitted.keys():
        raise ValueError("Admission count or identity mismatch")
    if any(event.action == "halt" for event in events):
        raise ValueError("Completed cell contains a budget halt")
    productive = {key for key, row in admitted.items() if row["purpose"] == "productive"}
    if len(outputs) != len(productive) or {row.call_id for row in outputs} != productive:
        raise ValueError("Productive call mismatch")
    plans = [row for row in admitted.values() if row.get("operation") == "planning"]
    if run.arm == "captainagent":
        if len(plans) != 3 + 2 * (team.team_size - 1):
            raise ValueError("Missing CaptainAgent planning")
    elif len(plans) != int(run.manifest.get("estimator") == "llm_planner" and team.origin == "estimator"):
        raise ValueError("Unexpected planner usage")
    slots = {agent.agent_id: agent.role_slot for agent in agents}
    turns = run.manifest["turns_per_slot"]
    active = {agent.agent_id: agent for agent in agents}
    for output in outputs:
        agent = active.get(output.agent_id)
        if agent is None or output.step < agent.active_from_step or (
            agent.active_to_step is not None and output.step > agent.active_to_step
        ):
            raise ValueError("Output from an inactive agent")
    if Counter(slots[row.agent_id] for row in outputs) != Counter({agent.role_slot: turns for agent in initial}):
        raise ValueError("Incomplete or unmatched turn schedule")

    if not arm.monitoring:
        if scores or any(
            row.component == "RTPM" and row.decision not in ("final_quality", "final_quality_missing")
            for row in decisions
        ) or any(
            row.get("operation") == "judge" for row in admitted.values()
        ):
            raise ValueError("Forbidden online monitoring")
    else:
        output_ids = {output.output_id for output in outputs}
        checked = [row["output_id"] for row in by_name.get("monitor_scored", [])]
        escalations = [row["output_id"] for row in by_name.get("escalate_l2", [])]
        skipped = [row["output_id"] for row in by_name.get("skip_l2", [])]
        if Counter(checked) != Counter(output_ids) or Counter(escalations + skipped) != Counter(output_ids):
            raise ValueError("Missing monitor or escalation decision")
        _audit_flags(outputs, by_name)
        judges = [row["trigger_id"] for row in admitted.values() if row.get("operation") == "judge"]
        if Counter(judges) != Counter(escalations) or Counter(
            row["output_id"] for row in by_name.get("judge_scored", [])
        ) != Counter(escalations):
            raise ValueError("Online judge mismatch")
        expected_layers = {(key, "l1_embed") for key in output_ids} | {(key, "l2_judge") for key in escalations}
        task = db.get_task(run.task_id)
        if task is not None and task.verifier_type:
            expected_layers.update((key, "l3_verifier") for key in output_ids)
        if {(row.output_id, row.layer) for row in scores} != expected_layers:
            raise ValueError("Missing or unexpected monitoring layers")

    if not arm.replacement:
        if swaps or len(initial) != len(agents) or any(row.component == "RE" for row in decisions) or (
            "handoff_budget_granted" in by_name or "replacement_denied_budget" in by_name
        ):
            raise ValueError("Forbidden replacement")
    else:
        flags = [row["output_id"] for row in by_name.get("flag_agent", [])]
        if Counter(flags) != Counter(event.output_id for event in swaps):
            raise ValueError("Missing or unexpected replacement outcome")
        requested = {row["event_id"] for row in by_name.get("request_handoff", [])}
        resolved = {row["event_id"] for name in ("handoff_budget_granted", "replacement_denied_budget")
                    for row in by_name.get(name, [])}
        required = {event.event_id for event in swaps if event.outcome in ("executed", "denied_budget", "cancelled")}
        if requested != resolved or not required <= requested or any(event.outcome == "pending" for event in swaps):
            raise ValueError("Unresolved handoff negotiation")
        applied = [event for event in swaps if event.outcome == "executed"]
        mode = "immediate" if run.framework == "langgraph" else "boundary"
        if any(event.swap_mode != mode for event in applied):
            raise ValueError("Replacement timing violates adapter capability")
        if len(applied) != len(by_name.get("replace_agent", [])) or len(applied) != len(agents) - len(initial):
            raise ValueError("Unconfirmed replacement")
