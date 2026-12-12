"""The agent's system prompt stays the same for a whole chat.

Claude ties a chat's earlier thinking to the exact prompt: if it
changed mid-chat, the next call would fail (a 400) and the backup
model would answer the rest of the chat. Two things used to change it:
a value hidden mid-chat (the placeholder note) and a new preference.
"""

from conftest import answer, calls

from ams_agent.pii import VAULT_KEY

PHONE = "98450 12345"


def prompts(main) -> list[str]:
    """The system prompt of each call the agent's model was sent."""
    return [sent[0].content for sent in main.seen]


def test_a_value_hidden_mid_chat_keeps_the_prompt(chat):
    chat.ask("How much leave do I have?", answer("Here it is."))
    chat.ask(f"Call me on {PHONE}: how much leave do I have?",
             answer("I'll call [PHONE_1]."))
    assert chat.state()[VAULT_KEY]  # something was hidden
    assert len(prompts(chat.main)) == 2
    assert len(set(prompts(chat.main))) == 1


def test_a_preference_saved_mid_chat_shows_from_the_next_chat(chat):
    chat.ask("How much leave do I have?", answer("Here it is."))
    chat.ask("Remember I like short answers.",
             calls(("remember_preference",
                    {"name": "answer_style", "value": "short"})),
             answer("Noted."))
    chat.ask("And sick days?", answer("Here they are."))
    seen = prompts(chat.main)
    assert len(seen) == 4 and len(set(seen)) == 1
    assert "answer_style = short" not in seen[0]
    # "New chat" in the app: a new chat ID, the same saved preferences.
    chat.config = {"configurable": {"thread_id": "a-new-chat"}}
    chat.ask("How much leave do I have?", answer("Here it is."))
    assert "answer_style = short" in prompts(chat.main)[-1]
