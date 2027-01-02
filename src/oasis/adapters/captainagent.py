"""Native AG2 CaptainAgent delegation with run-local, gateway-only model access."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from copy import deepcopy
from types import SimpleNamespace
from typing import Any, Final

from autogen import (
    Agent,
    ConversableAgent,
    GroupChat,
    GroupChatManager,
    LLMConfig,
    UserProxyAgent,
)
from autogen.agentchat.contrib.captainagent import AgentBuilder, CaptainAgent
from pydantic import BaseModel, ConfigDict, Field

from oasis.gateway.litellm_hooks import Gateway, validate_model_pinning
from oasis.opportunities import Opportunity

MODEL: Final = "gpt-4o-mini-2024-07-18"
MAX_EXPERTS: Final = 3


def resolve_captain_model() -> str:
    """Return the pinned CaptainAgent model, honoring OASIS_MODEL_DEFAULT."""
    override = os.environ.get("OASIS_MODEL_DEFAULT", "").strip()
    if override:
        validate_model_pinning(override)
        return override
    return MODEL


class Delegation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    group_name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,47}$")
    building_task: str = Field(min_length=1, max_length=4096)
    execution_task: str = Field(min_length=1, max_length=4096)


class _Captain(CaptainAgent):
    """AG2 0.11.5 merges nested settings in place. Give each run its own copy."""

    def __init__(self, config: LLMConfig, model: str) -> None:
        self.DEFAULT_NESTED_CONFIG = deepcopy(CaptainAgent.DEFAULT_NESTED_CONFIG)
        super().__init__(
            name="captain", llm_config=config, human_input_mode="NEVER", code_execution_config=False,
            nested_config={
                "autobuild_init_config": {"llm_config": config, "builder_model": model, "agent_model": model},
                "autobuild_build_config": {"coding": False, "code_execution_config": False},
                "group_chat_llm_config": False, "group_chat_config": {"speaker_selection_method": "round_robin"},
                "max_turns": 2,
            },
        )


class _BuilderClient:
    """Supply the response shape expected by AG2's native AgentBuilder."""

    def __init__(self, request: Callable[[str], str]) -> None:
        self.request = request
        self.names: list[str] = []

    def create(self, *, messages: list[dict[str, str]]) -> SimpleNamespace:
        content = self.request(messages[0]["content"])
        if not self.names:
            names = [name.strip() for name in content.split(",")]
            if (
                not 2 <= len(names) <= MAX_EXPERTS or len({name.casefold() for name in names}) != len(names)
                or any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,47}", name) for name in names)
                or any(name.casefold() in {"captain", "captainagent", "expert_summoner", "chat_manager"} for name in names)
            ):
                raise ValueError("CaptainAgent requires two or three distinct expert names")
            self.names = names
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class CaptainSession:
    """Run CaptainAgent's assistant and executor with one native expert group per task."""

    def __init__(
        self, gateway: Gateway, register_team: Callable[[list[ConversableAgent]], None],
        respond: Callable[[str, str, str], str],
        *,
        seed: int | None = None,
        task_id: str | None = None,
        model: str | None = None,
    ) -> None:
        self.gateway = gateway
        self.register_team = register_team
        self.respond = respond
        if (seed is None) != (task_id is None):
            raise ValueError("CaptainAgent seed and task_id must both be provided")
        self._seed = seed
        self._task_id = task_id
        self.model = model if model is not None else resolve_captain_model()
        validate_model_pinning(self.model)
        self._plan_count = 0
        # A placeholder prevents AG2 from constructing an independent provider client.
        self.config = LLMConfig({"model": self.model, "model_client_cls": "OasisGatewayOnly"})
        self.captain = _Captain(self.config, self.model)
        self.error: Exception | None = None
        self.answer: str | None = None
        self.task = ""
        self.captain.assistant.register_reply([Agent, None], self._reply)
        self.captain.executor.register_function({"seek_experts_help": self._delegate}, silent_override=True)
        # The native nested chat already returns a reviewed answer. Avoid a second provider summary.
        self.captain.register_nested_chats(
            [{"sender": self.captain.executor, "recipient": self.captain.assistant,
              "max_turns": 2, "silent": True, "summary_method": "last_msg"}],
            trigger=UserProxyAgent, position=0,
        )

    def _plan(self, prompt: str) -> str:
        self._plan_count += 1
        seed = (
            Opportunity(self._seed, self._task_id, "captain", self._plan_count).provider_seed("planning")
            if self._seed is not None and self._task_id is not None
            else None
        )
        response = self.gateway.call_supervision(
            "planning", model=self.model, messages=[{"role": "user", "content": prompt}],
            trigger_id=self.gateway.decision_log.run_id, seed=seed,
        )
        text = response["content"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Empty CaptainAgent planning response")
        return text

    def _reply(
        self, agent: ConversableAgent, messages: list[dict[str, Any]], **kwargs: Any,
    ) -> tuple[bool, Any]:
        if self.error is not None:
            raise self.error
        if len(messages) == 1:
            prompt = (
                f"{agent.system_message}\n\nTask:\n{self.task}\n"
                "Use seek_experts_help once. Return only JSON with group_name, building_task and execution_task. "
                "Use a short identifier for group_name. The experts can discuss text only."
            )
            delegation = Delegation.model_validate_json(self._plan(prompt))
            return True, {"content": "", "tool_calls": [{
                "id": "delegation", "type": "function",
                "function": {"name": "seek_experts_help", "arguments": delegation.model_dump_json()},
            }]}
        if not self.captain.executor.build_history or messages[-1].get("role") != "tool":
            raise ValueError("CaptainAgent did not receive an expert review")
        self.answer = self.respond(
            "captain", agent.system_message,
            f"Task:\n{self.task}\n\nExpert review:\n{messages[-1]['content']}\nReturn the final answer only.",
        )
        return True, self.answer

    def _expert(
        self, agent: ConversableAgent, messages: list[dict[str, Any]], **kwargs: Any,
    ) -> tuple[bool, str]:
        return True, self.respond(agent.name, agent.system_message, json.dumps(messages, ensure_ascii=False))

    def _delegate(self, group_name: str, execution_task: str, building_task: str) -> str:
        try:
            builder = AgentBuilder(
                llm_config=self.config, builder_model=self.model, agent_model=self.model, max_agents=MAX_EXPERTS,
            )
            builder.builder_model = _BuilderClient(self._plan)  # type: ignore[assignment]
            experts, config = builder.build(
                building_task=building_task, default_llm_config={}, coding=False, code_execution_config={},
            )
            self.register_team(experts)
            self.captain.executor.build_history[group_name] = config
            self.captain.executor.build_times += 1
            for expert in experts:
                expert.register_reply([Agent, None], self._expert)
            chat = GroupChat(
                agents=list(experts), messages=[], max_round=len(experts) + 1, speaker_selection_method="round_robin",
            )
            manager = GroupChatManager(
                groupchat=chat, llm_config=False, code_execution_config=False, human_input_mode="NEVER", silent=True,
            )
            experts[0].initiate_chat(
                manager, silent=True, message=self.captain.executor.AUTOBUILD_TASK_DESC.format(
                    general_task=self.task, manager_task=execution_task,
                ),
            )
            if len(chat.messages) != len(experts) + 1:
                raise ValueError("Incomplete CaptainAgent expert group")
            return self._plan(self.captain.executor.CONVERSATION_REVIEW_PROMPT.format(chat_history=chat.messages))
        except Exception as exc:  # AG2 otherwise converts a denied call into a tool result.
            self.error = exc
            raise

    def run(self, task: str) -> None:
        self.task = task
        user = UserProxyAgent(name="requester", llm_config=False, human_input_mode="NEVER", code_execution_config=False)
        result = user.initiate_chat(
            self.captain, message=task, max_turns=1, silent=True, summary_method="last_msg",
        )
        if self.error is not None:
            raise self.error
        if not self.answer or not self.answer.strip() or result.summary != self.answer:
            raise ValueError("CaptainAgent did not return a final answer")
