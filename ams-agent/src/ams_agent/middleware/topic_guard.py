"""The topic guard: off-topic questions get a fixed reply.

In:  TopicGuard(), first in the agent's middleware (agent.py).
Out: nothing (the agent runs), or OFF_TOPIC_REPLY, which ends the run.

How: one small model call checks the question against the allow-list
(prompts.py). Topic only, never permission (that's permissions.py).

Watch out: fails open: if the check fails, the question goes on.
"""

import logging

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from ams_agent.config import BACKUP, GUARD, GUARD_MESSAGES
from ams_agent.models import chat_model
from ams_agent.prompts import GUARD_PROMPT, SCOPE_SUMMARY

log = logging.getLogger(__name__)


OFF_TOPIC_REPLY = ("Sorry, that's outside what I can help with. I can"
                   f" answer questions about {SCOPE_SUMMARY}.")
GUARD_NAME = "topic_guard"  # marks the fixed reply among the messages


class TopicVerdict(BaseModel):
    on_topic: bool = Field(
        description="True if the last message asks about an allowed topic")


def transcript(messages: list) -> str:
    """The last few chat messages as text (tool steps left out)."""
    chat = [m for m in messages  # the reviewer's notes aren't the chat
            if isinstance(m, (HumanMessage, AIMessage)) and m.text.strip()
            and m.name != "reviewer"  # nor the chat's summary
            and not m.additional_kwargs.get("lc_source")]
    lines = [f"{'Employee' if isinstance(m, HumanMessage) else 'Assistant'}:"
             f" {m.text.strip()[:500]}" for m in chat[-GUARD_MESSAGES:]]
    return "<conversation>\n" + "\n".join(lines) + "\n</conversation>"


def is_guard_reply(message) -> bool:
    return isinstance(message, AIMessage) and message.name == GUARD_NAME


class TopicGuard(AgentMiddleware):
    """Runs once per question, before the agent starts."""

    def __init__(self, fallback: bool = True) -> None:
        super().__init__()
        self.classifier = chat_model(GUARD).with_structured_output(
            TopicVerdict)
        if fallback:  # main model down: the backup checks the topic
            self.classifier = self.classifier.with_fallbacks(
                [chat_model(BACKUP).with_structured_output(TopicVerdict)])

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state, runtime) -> dict | None:
        try:
            verdict = self.classifier.invoke(
                [SystemMessage(GUARD_PROMPT),
                 HumanMessage(transcript(state["messages"]))])
        # Fail open: a broken check must not block every question.
        except Exception as e:  # noqa: BLE001
            log.warning("topic guard failed (%s); letting the question"
                        " through", type(e).__name__)
            return None
        if verdict is None or verdict.on_topic:
            return None
        return {"messages": [AIMessage(OFF_TOPIC_REPLY, name=GUARD_NAME)],
                "jump_to": "end"}
