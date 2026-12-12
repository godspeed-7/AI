"""The brakes: a budget per question, so the agent loop can't run away.

In:  brakes(), first in the agent's middleware, and BudgetCount(), last
     (agent.py).
Out: a run that ends with STOP_REPLY when a budget runs out (the reason
     goes in response_metadata, never to the person).

How: limits on model calls, tool calls (handbook searches too), seconds
and tokens, counted in the run's state, so they restart each question.
HR gets bigger ones (config.HR_*): department-wide work takes more steps.

Watch out: checked between calls: a slow call still finishes. Counted
last in the list: after-model hooks run in reverse, and a later one's
jump (a reviewer's send-back) skips the rest.
"""

import copy
import logging
import time
from typing import Annotated, NotRequired

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
    hook_config,
)
from langchain.agents.middleware.model_call_limit import ModelCallLimitState
from langchain.agents.middleware.types import PrivateStateAttr
from langchain.messages import AIMessage
from langgraph.channels.untracked_value import UntrackedValue

from ams_agent.config import (
    BACKUP,
    BACKUP_MAX_SECONDS,
    HR_MAX_MODEL_CALLS,
    HR_MAX_SECONDS,
    HR_MAX_TOKENS,
    HR_MAX_TOOL_CALLS,
    MAX_MODEL_CALLS,
    MAX_SEARCHES,
    MAX_SECONDS,
    MAX_TOKENS,
    MAX_TOOL_CALLS,
)
from ams_agent.context import Role
from ams_agent.middleware.resilience import BREAKER, answered_by

log = logging.getLogger(__name__)

STOP_REPLY = ("Sorry, that took too many steps. Please ask again more"
              " simply, or ask People Operations.")
STOP_NAME = "budget"  # marks the stop reply among the messages


def stop(reason: str) -> dict:
    """End the run with the fixed reply; the reason is logged."""
    log.warning("question stopped: %s budget used up", reason)
    reply = AIMessage(STOP_REPLY, name=STOP_NAME,
                      response_metadata={"stopped_by": reason})
    return {"messages": [reply], "jump_to": "end"}


def stopped_by(message) -> str | None:
    """Which budget ended the run, if this is the stop reply."""
    if isinstance(message, AIMessage) and message.name == STOP_NAME:
        return message.response_metadata.get("stopped_by")
    return None


def for_hr(runtime) -> bool:
    """True when the asker is HR (from sign-in): the bigger budget."""
    context = getattr(runtime, "context", None)
    return context is not None and Role.HR in context.roles


class BudgetState(AgentState):
    # Per run (UntrackedValue), and never in the agent's input or output.
    run_started: NotRequired[Annotated[float, UntrackedValue,
                                       PrivateStateAttr]]
    run_tokens: NotRequired[Annotated[int, UntrackedValue,
                                      PrivateStateAttr]]
    run_backup: NotRequired[Annotated[bool, UntrackedValue,
                                      PrivateStateAttr]]


class RunBudget(AgentMiddleware):
    """Time and tokens for one question."""

    state_schema = BudgetState

    def __init__(self, seconds: float = MAX_SECONDS,
                 tokens: int = MAX_TOKENS, clock=time.monotonic,
                 backup_seconds: float = BACKUP_MAX_SECONDS) -> None:
        super().__init__()
        self.seconds, self.tokens, self.clock = seconds, tokens, clock
        self.backup_seconds = backup_seconds

    def before_agent(self, state, runtime) -> dict:
        return {"run_started": self.clock(), "run_tokens": 0,
                "run_backup": False}

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime) -> dict | None:
        now = self.clock()
        # The slower backup model gets its own, longer time.
        backup = state.get("run_backup") or BREAKER.is_open()
        limit = self.backup_seconds if backup else self.seconds
        tokens = self.tokens
        if for_hr(runtime):
            limit, tokens = max(limit, HR_MAX_SECONDS), HR_MAX_TOKENS
        if now - state.get("run_started", now) > limit:
            return stop("seconds")
        if state.get("run_tokens", 0) > tokens:
            return stop("tokens")
        return None


class CountState(BudgetState, ModelCallLimitState):
    pass


class BudgetCount(AgentMiddleware):
    """After each model call: the call, its tokens, and whether the
    backup answered. Last in the agent's middleware, so it runs first of
    the after-model hooks: a send-back can't skip it."""

    state_schema = CountState

    def after_model(self, state, runtime) -> dict | None:
        last = state["messages"][-1]
        used = (getattr(last, "usage_metadata", None) or {}).get(
            "total_tokens", 0)
        return {
            "run_tokens": state.get("run_tokens", 0) + used,
            "run_backup": (state.get("run_backup", False)
                           or answered_by(last) == BACKUP.name),
            "run_model_call_count": state.get("run_model_call_count", 0) + 1,
            "thread_model_call_count": (
                state.get("thread_model_call_count", 0) + 1),
        }


class ModelCallBudget(ModelCallLimitMiddleware):
    """LangChain's model call limit, ending with our reply; the calls
    are counted by BudgetCount."""

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime) -> dict | None:
        limit = HR_MAX_MODEL_CALLS if for_hr(runtime) else self.run_limit
        if state.get("run_model_call_count", 0) >= limit:
            return stop("model_calls")
        return None

    def after_model(self, state, runtime) -> None:
        return None

    async def aafter_model(self, state, runtime) -> None:
        return None


class ToolCallBudget(ToolCallLimitMiddleware):
    """LangChain's tool call limit (calls past it are refused, the model
    answers with what it has); HR's limit when HR asks. A copy carries
    that limit: the middleware is shared by every run."""

    def _limit(self, runtime) -> ToolCallLimitMiddleware:
        if self.tool_name is not None or not for_hr(runtime):
            return self
        hr = copy.copy(self)
        hr.run_limit = HR_MAX_TOOL_CALLS
        return hr

    @hook_config(can_jump_to=["end"])
    def after_model(self, state, runtime) -> dict | None:
        return ToolCallLimitMiddleware.after_model(
            self._limit(runtime), state, runtime)

    @hook_config(can_jump_to=["end"])
    async def aafter_model(self, state, runtime) -> dict | None:
        return await ToolCallLimitMiddleware.aafter_model(
            self._limit(runtime), state, runtime)


def brakes() -> list[AgentMiddleware]:
    """The budget middleware, in order; RunBudget first starts the clock."""
    return [
        RunBudget(),
        ModelCallBudget(run_limit=MAX_MODEL_CALLS),
        ToolCallBudget(run_limit=MAX_TOOL_CALLS),
        # Reworded searches escape the loop fingerprint; this caps them.
        ToolCallLimitMiddleware(tool_name="search_policies",
                                run_limit=MAX_SEARCHES),
    ]
