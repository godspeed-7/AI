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
    SummarizationMiddleware,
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
from ams_agent.memory import preferences
from ams_agent.middleware.budget import brakes
from ams_agent.middleware.loop_fingerprint import LoopFingerprint
from ams_agent.middleware.output_check import PromptLeakCheck
from ams_agent.middleware.personal_data import PersonalData
from ams_agent.middleware.resilience import recovery
from ams_agent.middleware.review import AnswerReview
from ams_agent.middleware.router import Router
from ams_agent.middleware.topic_guard import TopicGuard
from ams_agent.models import chat_model
from ams_agent.permissions import offer_by_role
from ams_agent.pii import VAULT_KEY
from ams_agent.prompts import PII_NOTE, SYSTEM_PROMPT
from ams_agent.tools.records import (
    CHANGES_DATA,
    HANDOVER_TOOLS,
    TOOLS,
    WRITE_TOOLS,
)


@dynamic_prompt
def with_asker(request: ModelRequest) -> str:
    """The fixed prompt, then who is asking (from the trusted context),
    what they asked to be remembered (memory.py) and, if anything was
    hidden in this chat, what the placeholders are."""
    context = request.runtime.context
    prompt = f"{SYSTEM_PROMPT}\n\n{about_asker(context)}"
    if kept := preferences(request.runtime.store, context.employee_id):
        prompt += ("\nThey asked you to remember: "
                   + ", ".join(f"{k} = {v}" for k, v in kept.items())
                   + ". Follow it; if they ask what you remember about"
                   " them, it is exactly this.")
    if request.state.get(VAULT_KEY):  # something was hidden in this chat
        prompt += f"\n{PII_NOTE}"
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
    return [*read_tools_from_mcp(), *HANDOVER_TOOLS, *WRITE_TOOLS]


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
            LoopFingerprint(),  # outside the tool retry: sees its result
            # Before any model or trace step sees the question.
            PersonalData(),
            TopicGuard(fallback),  # an off-topic question ends here
            # Off by default: every question sees every tool.
            *([Router(fallback)] if routing else []),
            # A long chat: its old part becomes a summary.
            SummarizationMiddleware(
                chat_model(SUMMARY, name="summary"),
                trigger=("tokens", SUMMARY_AT_TOKENS),
                keep=("messages", SUMMARY_KEEP_MESSAGES)),
            with_asker,  # before every model call
            offer_by_role,  # the tools this asker's roles may use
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
