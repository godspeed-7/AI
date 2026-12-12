"""What the app keeps after an answer, and for how long.

In:  open_memory() once per app; chat_id(employee_id) at sign-in.
Out: the checkpointer (chats, data/chats.sqlite), the store
     (preferences), the preference tools, ChatPreferences (read once
     per chat), history(), hidden_values(), pending(), unfinished(),
     delete_old_chats().

How: one chat per person, its ID from sign-in (nobody opens another's);
each step of a run is saved, so a stopped run can finish later; only
ALLOWED preferences are kept; old chats deleted (CHAT_KEEP_DAYS).

Watch out: two tabs as the same person share one chat.
"""

import sqlite3
from datetime import datetime, timedelta
from typing import Annotated, Literal, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import PrivateStateAttr
from langchain.messages import AIMessage, HumanMessage
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore

from ams_agent.config import CHAT_KEEP_DAYS, CHATS_DB_PATH, PREFERENCES_DB_PATH
from ams_agent.context import Context
from ams_agent.pii import VAULT_KEY, restore

# The only preferences kept across chats, and their allowed values.
ALLOWED = {"answer_style": ("short", "detailed")}
PREFERENCES_KEY = "chat_preferences"  # as the chat started, in its state


def chat_id(employee_id: str) -> str:
    """The person's chat: from sign-in, never from the chat or the URL."""
    return f"chat-{employee_id}"


def open_memory() -> tuple[SqliteSaver, SqliteStore]:
    """The durable checkpointer and store, and our own chats table."""
    CHATS_DB_PATH.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(CHATS_DB_PATH, check_same_thread=False)
    saver = SqliteSaver(con)
    saver.setup()
    # Its own file: two connections writing one file would lock it.
    # isolation_level=None: the store runs its own transactions.
    store = SqliteStore(sqlite3.connect(PREFERENCES_DB_PATH,
                                        check_same_thread=False,
                                        isolation_level=None))
    store.setup()
    con.execute("CREATE TABLE IF NOT EXISTS chats"
                " (employee_id TEXT PRIMARY KEY, last_used TEXT)")
    con.commit()
    return saver, store


def touch(saver: SqliteSaver, employee_id: str) -> None:
    """The person used their chat now (for retention)."""
    saver.conn.execute(
        "INSERT INTO chats VALUES (?, ?) ON CONFLICT(employee_id)"
        " DO UPDATE SET last_used = excluded.last_used",
        (employee_id, datetime.now().isoformat(timespec="seconds")))
    saver.conn.commit()


def delete_old_chats(saver: SqliteSaver, days: int = CHAT_KEEP_DAYS,
                     now: datetime | None = None) -> list[str]:
    """Delete every chat unused for `days`; returns whose."""
    cutoff = ((now or datetime.now()) - timedelta(days=days)).isoformat()
    old = [r[0] for r in saver.conn.execute(
        "SELECT employee_id FROM chats WHERE last_used < ?", (cutoff,))]
    for employee_id in old:
        saver.delete_thread(chat_id(employee_id))
        saver.conn.execute("DELETE FROM chats WHERE employee_id = ?",
                           (employee_id,))
    saver.conn.commit()
    return old


def new_chat(saver: SqliteSaver, employee_id: str) -> None:
    """Forget the person's chat (the "New chat" button)."""
    saver.delete_thread(chat_id(employee_id))


def hidden_values(agent, employee_id: str) -> dict[str, str]:
    """The chat's placeholders and their real values (personal_data.py),
    to put back for the screen."""
    state = agent.get_state({"configurable":
                             {"thread_id": chat_id(employee_id)}})
    return (state.values.get(VAULT_KEY) or {}) if state else {}


def _typed(m) -> bool:
    """A question the person typed (not a reviewer note or a summary)."""
    return (isinstance(m, HumanMessage) and not m.name
            and not m.additional_kwargs.get("lc_source"))


def history(agent, employee_id: str) -> list[dict]:
    """The saved chat as questions and answers (steps aren't kept),
    with the real values back in place of the placeholders."""
    state = agent.get_state({"configurable":
                             {"thread_id": chat_id(employee_id)}})
    vault = (state.values.get(VAULT_KEY) or {}) if state else {}
    turns = []
    for m in state.values.get("messages", []) if state else []:
        if _typed(m):
            turns.append({"question": restore(m.text, vault), "steps": [],
                          "answer": ""})
        elif isinstance(m, AIMessage) and m.text.strip() and turns:
            # the last answer in the turn
            turns[-1]["answer"] = restore(m.text, vault)
    return turns


def pending(agent, employee_id: str):
    """A write (booking, decision, case) still waiting for Confirm in
    this chat, or None."""
    state = agent.get_state({"configurable":
                             {"thread_id": chat_id(employee_id)}})
    interrupts = getattr(state, "interrupts", ()) if state else ()
    return interrupts[0].value if interrupts else None


def unfinished(agent, employee_id: str) -> str | None:
    """The question of a run that stopped half-way (the app restarted,
    or the person asked again while it ran), or None. Not one waiting
    for Confirm (pending), nor one that failed: the person saw the
    error, and asking again starts afresh."""
    state = agent.get_state({"configurable":
                             {"thread_id": chat_id(employee_id)}})
    if (not state or not state.next or state.interrupts
            or any(task.error for task in state.tasks)):
        return None
    vault = state.values.get(VAULT_KEY) or {}
    asked = [m for m in state.values.get("messages", []) if _typed(m)]
    return restore(asked[-1].text, vault) if asked else ""


def preferences(store, employee_id: str) -> dict:
    """What the person asked the assistant to remember."""
    if store is None:
        return {}
    return {item.key: item.value["value"]
            for item in store.search(("preferences", employee_id))}


class ChatPreferencesState(AgentState):
    # PREFERENCES_KEY. Kept with the chat (checkpointer), never in the
    # agent's output.
    chat_preferences: NotRequired[Annotated[dict[str, str],
                                            PrivateStateAttr]]


class ChatPreferences(AgentMiddleware):
    """The preferences as they were when the chat started, kept with it:
    the prompt (agent.py) reads these, so it stays the same all chat.
    One saved or forgotten later shows in this chat through the tool's
    reply, and in the prompt from the next chat."""

    state_schema = ChatPreferencesState

    def before_agent(self, state, runtime) -> dict | None:
        if PREFERENCES_KEY in state:
            return None
        return {PREFERENCES_KEY: preferences(runtime.store,
                                             runtime.context.employee_id)}


@tool(parse_docstring=True)
def remember_preference(runtime: ToolRuntime[Context],
                        name: Literal["answer_style"],
                        value: Literal["short", "detailed"]) -> str:
    """Remember how the signed-in employee wants to be answered, for
    their later chats too. Only when they ask for it.

    Args:
        name: Which preference: answer_style.
        value: For answer_style: short or detailed.
    """
    if value not in ALLOWED.get(name, ()):
        return f"Can't remember that: only {ALLOWED} are kept."
    runtime.store.put(("preferences", runtime.context.employee_id), name,
                      {"value": value})
    return (f"Remembered: {name} = {value}. Say 'forget my preferences'"
            " to remove it.")


@tool
def forget_preferences(runtime: ToolRuntime[Context]) -> str:
    """Forget everything remembered about how the signed-in employee wants
    to be answered."""
    namespace = ("preferences", runtime.context.employee_id)
    for item in runtime.store.search(namespace):
        runtime.store.delete(namespace, item.key)
    return "Forgotten: no preferences are kept now."
