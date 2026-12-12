"""A long chat's summary: old messages become one, newest kept, minus
their thinking.

In:  every model call; the chat so far.
Out: past SUMMARY_AT_TOKENS, a summary plus the newest messages, with
     the thinking blocks taken out of the kept replies.

How: LangChain's SummarizationMiddleware, then the kept AI messages lose
their thinking blocks (their text and tool calls stay). Claude seals
each thinking block to everything before it; after the summary that is
different, so the API refuses the call ("bound to a different
conversation", Anthropic's preserved-thinking docs) - their fix for
keep-tail summaries is to drop that thinking.

Watch out: Claude loses its earlier reasoning once, at the summary.
"""

from typing import Any

from langchain.agents.middleware import SummarizationMiddleware
from langchain.messages import AIMessage

# Claude's thinking ("thinking", "redacted_thinking"), and LangChain's
# standard name for it ("reasoning").
THINKING = {"thinking", "redacted_thinking", "reasoning"}


def without_thinking(message: Any) -> Any:
    """An AI message without its thinking blocks; others unchanged."""
    if not isinstance(message, AIMessage) or isinstance(message.content,
                                                        str):
        return message
    kept = [b for b in message.content
            if not (isinstance(b, dict) and b.get("type") in THINKING)]
    if len(kept) == len(message.content):
        return message
    return message.model_copy(update={"content": kept})


class ChatSummary(SummarizationMiddleware):
    """The summary, with the kept replies' thinking taken out."""

    @staticmethod
    def _drop_thinking(update: dict | None) -> dict | None:
        if update is None:  # no summary this time
            return None
        return {**update,
                "messages": [without_thinking(m)
                             for m in update["messages"]]}

    def before_model(self, state, runtime):
        return self._drop_thinking(super().before_model(state, runtime))

    async def abefore_model(self, state, runtime):
        return self._drop_thinking(
            await super().abefore_model(state, runtime))
