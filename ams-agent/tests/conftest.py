"""Shared set-up for the tests: scripted fake models, a copy of the HR
database for each test, and helpers to ask and to confirm.

No API key, no cost, nothing traced: every model is a fake that replies
from a list, and tracing is switched off before anything is imported.
"""

import os

for key in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_API_KEY",
            "LANGFUSE_TRACING", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
    os.environ.pop(key, None)
# A dummy key, set before config.py loads .env (which never overrides):
# a model call that slipped past the fakes fails instead of costing.
os.environ["ANTHROPIC_API_KEY"] = "no-real-calls-in-tests"

import shutil
import time
from collections import deque
from itertools import count

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command
from pydantic import Field

import ams_agent.agent as agent_mod
import ams_agent.middleware.resilience as resilience_mod
import ams_agent.middleware.review as review_mod
import ams_agent.middleware.router as router_mod
import ams_agent.middleware.topic_guard as guard_mod
import ams_agent.tools.policy_search as search_mod
from ams_agent import config
from ams_agent.context import context_for

ANANYA = "AMS-1015"  # an employee in Bengaluru
HANDBOOK = "Employee 4.2.1: up to 10 unused annual days carry over."
ids = count(1)


class Scripted(BaseChatModel):
    """A chat model that gives the next reply from its list; an
    exception in the list is raised instead (a model that's down)."""

    replies: deque = Field(default_factory=deque)
    seen: list = Field(default_factory=list)  # what each call was sent

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        reply = self.replies.popleft()
        if isinstance(reply, Exception):
            raise reply
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def bind_tools(self, tools, **kwargs):
        return self


class Verdict:
    """A structured-output model (guard, reviewer) that always passes."""

    def __init__(self, make):
        self.make = make

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda _: self.make(schema))

    def with_fallbacks(self, others):
        return self


def calls(*pairs) -> AIMessage:
    """The model asking for tools: calls(("get_profile", {}), ...)."""
    return AIMessage("", tool_calls=[
        {"name": name, "args": args, "id": f"call_{next(ids)}"}
        for name, args in pairs])


def answer(text: str = "Done.", **meta) -> AIMessage:
    return AIMessage(text, response_metadata=meta)


class Down(Exception):
    """A provider error that can pass, like Anthropic's 529."""
    status_code = 529


@pytest.fixture
def hr_db(tmp_path, monkeypatch):
    """A fresh copy of the HR database for each test."""
    copy = tmp_path / "hr.sqlite"
    shutil.copy(config.DB_PATH, copy)
    monkeypatch.setattr(config, "DB_PATH", copy)
    # The audit log too: tests never write to the real one.
    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "audit.sqlite")
    return copy


@pytest.fixture
def models(monkeypatch, hr_db):
    """The agent's model and the backup, scripted; the guard and the
    reviewer always pass; retries don't wait; the search is a fake."""
    main, backup = Scripted(), Scripted()
    monkeypatch.setattr(agent_mod, "chat_model", lambda *a, **k: main)
    monkeypatch.setattr(resilience_mod, "chat_model", lambda *a, **k: backup)
    monkeypatch.setattr(guard_mod, "chat_model", lambda *a, **k: Verdict(
        lambda s: s(on_topic=True)))
    monkeypatch.setattr(review_mod, "chat_model", lambda *a, **k: Verdict(
        lambda s: s(approved=True, problems=[])
        if "problems" in s.model_fields else s(approved=True)))
    monkeypatch.setattr(router_mod, "chat_model", lambda *a, **k: None)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    monkeypatch.setattr(search_mod, "retrieve", lambda queries, _: [[]])
    monkeypatch.setattr(search_mod, "format_docs", lambda docs: HANDBOOK)
    resilience_mod.BREAKER.in_a_row, resilience_mod.BREAKER.opened = 0, None
    return main, backup


class Chat:
    """One chat with a fresh agent: ask(), then confirm() a pause."""

    def __init__(self, main: Scripted, who: str = ANANYA,
                 fallback: bool = False):
        self.main, self.context = main, context_for(who)
        self.agent = agent_mod.build_agent(fallback=fallback,
                                           tools_from_mcp=False,
                                           routing=False)
        self.config = {"configurable": {"thread_id": f"t{next(ids)}"}}
        self.new: list = []  # the messages of the last question

    def _run(self, given, replies) -> dict:
        self.main.replies.extend(replies)
        before = len(self.state().get("messages", []))
        out = self.agent.invoke(given, context=self.context,
                                config=self.config)
        self.new = out["messages"][before:]
        return out

    def ask(self, question: str, *replies) -> dict:
        return self._run({"messages": [HumanMessage(question)]}, replies)

    def confirm(self, yes: bool = True, *replies) -> dict:
        return self._run(Command(resume={"confirmed": yes}), replies)

    def state(self) -> dict:
        return self.agent.get_state(self.config).values

    def tool_results(self) -> list:
        return [m for m in self.new if m.type == "tool"]


@pytest.fixture
def chat(models):
    """A chat as Ananya, with the backup model off (as the evals)."""
    return Chat(models[0])
