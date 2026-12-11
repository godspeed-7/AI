"""Personal data the person types is swapped for placeholders first.

In:  PersonalData(), before the topic guard (agent.py).
Out: the new message with [PHONE_1]-style placeholders, in the chat for
     good; the chat's vault (placeholder -> value) in the state.

How: pii.hide() on the new question, before any model (guard, agent,
summary, reviewer) or trace step sees it.

Watch out: the screen needs pii.restore() with the vault (app.py,
memory.history); no tool takes free text, so no tool needs it.
"""

from typing import Annotated, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import PrivateStateAttr
from langchain.messages import HumanMessage

from ams_agent.pii import VAULT_KEY, analyzer, hide


class PersonalDataState(AgentState):
    # pii.VAULT_KEY. Kept with the chat (checkpointer), never in the
    # agent's output; traces show it as "[hidden]".
    pii_vault: NotRequired[Annotated[dict[str, str], PrivateStateAttr]]


class PersonalData(AgentMiddleware):
    """Runs once per question, before the agent starts."""

    state_schema = PersonalDataState

    def __init__(self) -> None:
        super().__init__()
        analyzer()  # loads Presidio now, not during the first question

    def before_agent(self, state, runtime) -> dict | None:
        question = state["messages"][-1]
        if not isinstance(question, HumanMessage):
            return None
        typed = str(question.text)  # a plain str: spaCy wants nothing else
        text, vault = hide(typed, state.get(VAULT_KEY) or {})
        if text == typed:
            return None
        # Same ID: the chat's copy is replaced, not added to.
        return {"messages": [question.model_copy(update={"content": text})],
                VAULT_KEY: vault}
