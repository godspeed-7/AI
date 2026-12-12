"""The policy engine: one place every tool call passes through, in code.

In:  each tool call, with the asker's roles (from sign-in).
Out: decide() -> allow, ask or deny; PolicyCheck, the middleware that
     acts on it and writes every call to the audit log (audit.py).

How: LEVELS gives each tool its level: reads allow, a change to records
or a message out asks; a tool not listed, or not for the asker's roles
(permissions.TOOL_ROLES), is denied. "Ask" tools check first, then show
the exact action and pause for Confirm themselves.

Watch out: a new tool needs a level here, or it's denied. The MCP
server's calls don't come through here (the outside app's agent runs).
"""

import json
from enum import StrEnum

from langchain.agents.middleware import AgentMiddleware
from langchain.messages import ToolMessage
from langgraph.errors import GraphInterrupt
from langgraph.types import Command

from ams_agent import audit
from ams_agent.permissions import NOT_ALLOWED, may_use


class Decision(StrEnum):
    ALLOW = "allow"  # runs
    ASK = "ask"  # runs; the tool shows the action and waits for Confirm
    DENY = "deny"  # never runs


ALLOW, ASK = Decision.ALLOW, Decision.ASK
LEVELS = {
    # Reads: nothing changes.
    **dict.fromkeys([
        "get_profile", "get_leave_balance", "get_leave_requests",
        "get_projects", "get_pay", "get_ratings", "get_expense_claims",
        "get_assets", "get_tickets", "get_trainings", "get_team",
        "search_policies", "get_department_leave", "get_department_claims",
        "calculate", "helper", "get_requests_to_approve", "get_open_cases",
    ], ALLOW),
    # The chat's own to-do list, and how the person wants answers: theirs
    # alone, asked for in their own words.
    "write_todos": ALLOW,
    "remember_preference": ALLOW,
    "forget_preferences": ALLOW,
    # A change to the HR records, or a message out of the company.
    **dict.fromkeys([
        "submit_leave_request", "decide_leave_requests", "hand_to_hr",
        "close_hr_case", "send_department_review",
    ], ASK),
}


def decide(context, tool: str) -> tuple[Decision, str]:
    """allow / ask / deny for this asker and tool, and why a deny."""
    level = LEVELS.get(tool)
    if level is None:
        return Decision.DENY, "unknown tool"
    if not may_use(context, tool):
        return Decision.DENY, "not for the asker's roles"
    return level, ""


def outcome(result) -> str:
    """How a call ended, from its result: done, error, cancelled or
    not run (a repeat the loop fingerprint skipped)."""
    # Here, not at the top: loop_fingerprint imports the tools, and the
    # helper (a tool) imports this module.
    from ams_agent.middleware.loop_fingerprint import REPEAT
    message = result
    if isinstance(result, Command):
        found = (result.update or {}).get("messages") or [None]
        message = found[-1]
    if not isinstance(message, ToolMessage):
        return "done"
    if message.response_metadata.get(REPEAT):
        return "not run: a repeat"
    try:
        data = json.loads(message.text)
    except ValueError:
        data = None
    if message.status == "error" or (isinstance(data, dict)
                                     and "error" in data):
        return "error"
    if isinstance(data, dict) and "cancelled" in data:
        return "cancelled"
    return "done"


class PolicyCheck(AgentMiddleware):
    """Every tool call: decided, then run or refused, then logged."""

    def _denied(self, request) -> ToolMessage | None:
        call, context = request.tool_call, request.runtime.context
        decision, why = decide(context, call["name"])
        if decision is not Decision.DENY:
            return None
        audit.record(context, call, decision, f"denied: {why}")
        return ToolMessage(json.dumps({"error": NOT_ALLOWED}),
                           tool_call_id=call["id"], name=call["name"],
                           status="error")

    def _ran(self, request, result):
        call, context = request.tool_call, request.runtime.context
        audit.record(context, call, decide(context, call["name"])[0],
                     outcome(result))
        return result

    def _paused(self, request) -> None:
        call, context = request.tool_call, request.runtime.context
        audit.record(context, call, Decision.ASK, "waiting for Confirm")

    def wrap_tool_call(self, request, handler):
        if denied := self._denied(request):
            return denied
        try:
            result = handler(request)
        except GraphInterrupt:  # the tool paused for Confirm
            self._paused(request)
            raise
        return self._ran(request, result)

    async def awrap_tool_call(self, request, handler):
        if denied := self._denied(request):
            return denied
        try:
            result = await handler(request)
        except GraphInterrupt:
            self._paused(request)
            raise
        return self._ran(request, result)
