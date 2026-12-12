"""The helper: one part of a bigger job, done in a fresh context.

In:  a brief written by the agent; optionally, tool names to narrow to.
Out: helper(), HR only: the helper's short reply (at most
     HELPER_MAX_CHARS), never its steps; its lookups ride along as the
     tool message's artifact, for the checks (not for the model).

How: a small agent made per call: HELPER_PROMPT plus the asker, the read
tools the asker may use (narrowed if asked), its own call limits. Called
several times, several helpers; each starts from the brief alone.

Watch out: the model may narrow the tools, never widen them: permissions
come from the asker's sign-in. No writes, no helpers of its own. Its
reply is a claim; only its lookups are evidence (review.py).
"""

import json

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import ToolRuntime, tool

from ams_agent.config import (
    AGENT,
    HELPER_MAX_CHARS,
    HELPER_MAX_MODEL_CALLS,
    HELPER_MAX_TOOL_CALLS,
)
from ams_agent.context import Context, Role, about_asker
from ams_agent.models import chat_model
from ams_agent.permissions import NOT_ALLOWED, may_use, offer_by_role
from ams_agent.policy import PolicyCheck
from ams_agent.prompts import HELPER_PROMPT


def helper_tools(context: Context, names: list[str] | None) -> list:
    """The read tools this asker may use, narrowed to names if given;
    ValueError for a name outside them."""
    # Here, not at the top: records.py lists the helper among the tools.
    from ams_agent.tools.records import DEPARTMENT_TOOLS, READ_TOOLS
    allowed = [t for t in [*READ_TOOLS, *DEPARTMENT_TOOLS]
               if may_use(context, t.name)]
    if not names:
        return allowed
    unknown = set(names) - {t.name for t in allowed}
    if unknown:
        raise ValueError(
            f"Not a helper tool: {', '.join(sorted(unknown))}. Use some"
            f" of: {', '.join(t.name for t in allowed)}.")
    return [t for t in allowed if t.name in names]


def run_helper(context: Context, brief: str,
               names: list[str] | None = None) -> tuple[str, list[str]]:
    """Run one helper on the brief: its last message, cut to length, and
    its lookups ("tool: result")."""
    agent = create_agent(
        chat_model(AGENT, name="helper"),
        tools=helper_tools(context, names),
        system_prompt=f"{HELPER_PROMPT}\n\n{about_asker(context)}",
        context_schema=Context,
        middleware=[
            ModelCallLimitMiddleware(run_limit=HELPER_MAX_MODEL_CALLS,
                                     exit_behavior="end"),
            ToolCallLimitMiddleware(run_limit=HELPER_MAX_TOOL_CALLS),
            offer_by_role,
            PolicyCheck(),  # its calls are decided and logged too
        ],
    )
    out = agent.invoke({"messages": [HumanMessage(brief)]}, context=context)
    reply = out["messages"][-1].text.strip() or "The helper found nothing."
    if len(reply) > HELPER_MAX_CHARS:
        reply = reply[:HELPER_MAX_CHARS] + " [cut: the reply was too long]"
    lookups = [f"{m.name}: {m.text}" for m in out["messages"]
               if isinstance(m, ToolMessage)]
    return reply, lookups


@tool(parse_docstring=True, response_format="content_and_artifact")
def helper(runtime: ToolRuntime[Context], brief: str,
           tools: list[str] | None = None) -> tuple[str, list[str]]:
    """Hand one self-contained part of a bigger job to a helper. It
    starts fresh, seeing only your brief, makes its own lookups, and
    returns a short answer. Use it when a part needs many lookups of its
    own (e.g. looking into each of several claims or people); not for
    one or two calls you can make yourself. For several parts, call it
    once per part: they run at once. It can read, never change anything.

    Args:
        brief: Everything the helper needs: the goal, the IDs or names
            involved, and what to send back.
        tools: Optional: only these tools for the helper (by name), e.g.
            ["get_expense_claims", "search_policies"]. Default: all the
            read tools you have.
    """
    context = runtime.context
    if Role.HR not in context.roles:  # offered to HR only; checked again
        return json.dumps({"error": NOT_ALLOWED}), []
    try:
        return run_helper(context, brief, tools)
    except ValueError as e:
        return json.dumps({"error": str(e)}), []
