"""A long chat's summary: the kept replies lose their thinking (Claude
refuses thinking sealed to a chat that has since changed); a chat that
isn't summarised keeps it.

Scripted models, no API calls.
"""

import pytest
from conftest import Chat, answer
from langchain_core.messages import AIMessage

import ams_agent.agent as agent_mod

LONG = "Tell me about my leave. " * 40  # about 240 tokens


def thoughtful(text: str) -> AIMessage:
    """A Claude reply that starts with a thinking block."""
    return AIMessage([
        {"type": "thinking", "thinking": "Let me check.",
         "signature": "sealed-to-this-chat"},
        {"type": "text", "text": text}])


def has_thinking(messages) -> bool:
    return any(isinstance(b, dict) and b.get("type") == "thinking"
               for m in messages if isinstance(m.content, list)
               for b in m.content)


@pytest.fixture
def short_chat(models, monkeypatch):
    """A chat summarised past 100 tokens, keeping the newest 2 messages
    (set before the agent is built)."""
    monkeypatch.setattr(agent_mod, "SUMMARY_AT_TOKENS", 100)
    monkeypatch.setattr(agent_mod, "SUMMARY_KEEP_MESSAGES", 2)
    return Chat(models[0])


def test_kept_replies_lose_their_thinking(short_chat):
    chat = short_chat
    chat.ask("Hi", thoughtful("First answer."))
    # Now past 100 tokens: the summary's call, then the agent's.
    chat.ask(LONG, answer("Summary of the chat."), answer())
    sent = chat.main.seen[-1]  # the agent's call after the summary
    assert "Summary of the chat." in sent[1].text  # [system, summary...]
    assert any(m.text == "First answer." for m in sent)  # kept...
    assert not has_thinking(sent)  # ...without its thinking
    assert not has_thinking(chat.state()["messages"])  # saved so


def test_no_summary_keeps_the_thinking(chat):
    chat.ask("Hi", thoughtful("First answer."))
    chat.ask("And my claims?", answer())
    assert has_thinking(chat.main.seen[-1])  # sent back unchanged
