"""The AMS agent: the model, the tools and the instructions, in a loop.

In:  build_agent(); then invoke / stream with the new message, the
     asker's context and the chat ID.
Out: the run's messages; final_answer() picks out the answer.

How: create_agent (ReAct loop) wrapped in middleware: brakes, loop
fingerprint, personal data hidden, topic guard, router (if on), role
filter, backup model, prompt cache, reviewer, output check.

Watch out: without memory.py's checkpointer, chats live in memory.
"""

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelRequest,
    ToolRetryMiddleware,
    dynamic_prompt,
)
from langchain.messages import AIMessage, AnyMessage
from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from ams_agent.config import (
    AGENT,
    PROMPT_CACHE_TTL,
    ROUTING,
    SUMMARY,
    SUMMARY_AT_TOKENS,
    SUMMARY_KEEP_MESSAGES,
    TOOL_RETRIES,
    TOOLS_FROM_MCP,
)
from ams_agent.context import Context, about_asker
from ams_agent.memory import PREFERENCES_KEY, ChatPreferences
from ams_agent.middleware.budget import BudgetCount, brakes
from ams_agent.middleware.loop_fingerprint import LoopFingerprint
from ams_agent.middleware.output_check import PromptLeakCheck
from ams_agent.middleware.personal_data import PersonalData
from ams_agent.middleware.resilience import recovery
from ams_agent.middleware.review import AnswerReview
from ams_agent.middleware.router import Router
from ams_agent.middleware.summary import ChatSummary
from ams_agent.middleware.topic_guard import TopicGuard
from ams_agent.middleware.todo_list import HrTodoList
from ams_agent.models import chat_model
from ams_agent.permissions import offer_by_role
from ams_agent.policy import PolicyCheck
from ams_agent.prompts import SYSTEM_PROMPT
from ams_agent.tools.records import (
    CHANGES_DATA,
    DEPARTMENT_TOOLS,
    HANDOVER_TOOLS,
    HELPER_TOOLS,
    MATH_TOOLS,
    SEND_TOOLS,
    TOOLS,
    WRITE_TOOLS,
)


@dynamic_prompt
def with_asker(request: ModelRequest) -> str:
    """The fixed prompt, then who is asking (from the trusted context)
    and what they had asked to be remembered when this chat started
    (memory.py). The same all chat: Claude ties a chat's earlier
    thinking to the exact prompt, so a change would fail the next call
    (a 400) and the backup would answer the rest of the chat."""
    prompt = f"{SYSTEM_PROMPT}\n\n{about_asker(request.runtime.context)}"
    if kept := request.state.get(PREFERENCES_KEY):
        prompt += ("\nWhen this chat started, they had asked you to"
                   " remember: "
                   + ", ".join(f"{k} = {v}" for k, v in kept.items())
                   + ". Follow it unless they change it in this chat; if"
                   " they ask what you remember about them, it is this,"
                   " with any change made in this chat.")
    return prompt


def tool_failed(error: Exception) -> str:
    """What the model reads when a tool keeps failing."""
    return (f"This tool is unavailable right now ({type(error).__name__})."
            " Answer from the other tools if you can, and say that this"
            " part couldn't be checked.")


def write_failed(error: Exception) -> str:
    """What the model reads when a write fails: it may have been saved."""
    return (f"Saving failed ({type(error).__name__}); it may or may not"
            " have been saved. Calling the same tool again is safe: it"
            " says if it was already saved, and otherwise asks the person"
            " again. Tell the person what happened.")


class WriteFailure(ToolRetryMiddleware):
    """For the writes: no retry (a write that timed out may have gone
    through), just the message above."""


def agent_tools(from_mcp: bool) -> list:
    """Our own tools; with from_mcp, the read ones from the HR MCP
    server instead (the server must be running)."""
    if not from_mcp:
        return TOOLS
    # Imported only when used: off, the MCP client never loads.
    from ams_agent.tools.mcp_client import read_tools_from_mcp
    return [*read_tools_from_mcp(), *DEPARTMENT_TOOLS, *HELPER_TOOLS,
            *MATH_TOOLS, *HANDOVER_TOOLS, *WRITE_TOOLS, *SEND_TOOLS]


def build_agent(fallback: bool = True, checkpointer=None, store=None,
                tools_from_mcp: bool = TOOLS_FROM_MCP,
                routing: bool = ROUTING):
    """The agent, ready to invoke or stream. Every call needs a chat ID:
    config={"configurable": {"thread_id": ...}}. fallback=False (the
    evals): no backup model, for the guard nor the agent. checkpointer,
    store: the app's durable ones (memory.py); in memory by default.
    tools_from_mcp: the read tools through MCP (config.TOOLS_FROM_MCP).
    routing: only the question's routes' tools (config.ROUTING)."""
    tools = agent_tools(tools_from_mcp)
    return create_agent(
        chat_model(AGENT, client_retries=False),  # retries: recovery()
        tools=tools,
        context_schema=Context,  # the prompt: with_asker, below
        middleware=[
            *brakes(),  # first: the clock starts before the guard
            # Every tool call, first: allow, ask or deny, then logged.
            PolicyCheck(),
            LoopFingerprint(),  # outside the tool retry: sees its result
            # Before any model or trace step sees the question.
            PersonalData(),
            TopicGuard(fallback),  # an off-topic question ends here
            # Off by default: every question sees every tool.
            *([Router(fallback)] if routing else []),
            # A long chat: its old part becomes a summary (the kept
            # replies lose their thinking: middleware/summary.py).
            ChatSummary(
                chat_model(SUMMARY, name="summary"),
                trigger=("tokens", SUMMARY_AT_TOKENS),
                keep=("messages", SUMMARY_KEEP_MESSAGES)),
            ChatPreferences(),  # read once, as the chat starts
            with_asker,  # before every model call
            offer_by_role,  # the tools this asker's roles may use
            HrTodoList(),  # HR's to-do list, for department-wide work
            *recovery(fallback),  # retry, backup model, circuit breaker
            # Prompt caching. Inside recovery, so it sees the model that
            # actually answers; it does nothing on the backup (not Claude).
            AnthropicPromptCachingMiddleware(
                ttl=PROMPT_CACHE_TTL, unsupported_model_behavior="ignore"),
            # Reads get a retry; writes never do (they may have gone
            # through), and each write checks for its twin instead.
            ToolRetryMiddleware(max_retries=TOOL_RETRIES,
                                on_failure=tool_failed,
                                tools=[t.name for t in tools
                                       if t.name not in CHANGES_DATA]),
            WriteFailure(max_retries=0, on_failure=write_failed,
                         tools=sorted(CHANGES_DATA)),
            AnswerReview(about_asker),  # a second look at each draft
            PromptLeakCheck(SYSTEM_PROMPT),  # after the answer
            # Last, so its after-model hook runs first: a send-back
            # (AnswerReview) can't skip counting the call and its tokens.
            BudgetCount(),
        ],
        # Each chat's state, so a booking can pause for Confirm and resume;
        # the app's is on disk (memory.py), so it survives restarts.
        checkpointer=checkpointer or InMemorySaver(),
        store=store or InMemoryStore(),  # preferences across chats
    )


def final_answer(messages: list[AnyMessage]) -> str:
    """The text of the last model message: the agent's answer."""
    for message in reversed(messages):
        if isinstance(message, AIMessage) and message.text.strip():
            return message.text.strip()
    return ""
