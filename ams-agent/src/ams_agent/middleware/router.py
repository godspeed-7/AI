"""Intent routing: sort the question, then offer only the tools it needs.

In:  Router(), after the topic guard (agent.py), when config.ROUTING is on.
Out: the question's routes in the agent's state (e.g. ["leave"]); every
     model call then sees only those routes' tools plus ALWAYS_TOOLS.

How: one small model call per question picks up to MAX_ROUTES names
from config.ROUTES (prompts.ROUTER_PROMPT); general = every tool.

Watch out: a wrong route hides a needed tool, so unsure means general,
and so does a failed call (fail open). The role filter still applies.
"""

import logging
from typing import Annotated, Literal, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import PrivateStateAttr
from langchain.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from ams_agent.config import ALWAYS_TOOLS, BACKUP, MAX_ROUTES, ROUTER, ROUTES
from ams_agent.middleware.topic_guard import transcript
from ams_agent.models import chat_model
from ams_agent.prompts import ROUTER_PROMPT

log = logging.getLogger(__name__)

ROUTE_KEY = "route"
GENERAL = "general"


class Routes(BaseModel):
    routes: list[Literal[*ROUTES]] = Field(  # type: ignore[valid-type]
        min_length=1,
        description=f"The routes the last message needs, at most"
                    f" {MAX_ROUTES}; general when unsure")


class RouterState(AgentState):
    route: NotRequired[Annotated[list[str], PrivateStateAttr]]


def tools_for(routes: list[str]) -> set[str] | None:
    """The tool names these routes offer; None means every tool."""
    if not routes or GENERAL in routes or len(routes) > MAX_ROUTES:
        return None
    names = set(ALWAYS_TOOLS)
    for route in routes:
        names.update(ROUTES[route].tools)
    return names


class Router(AgentMiddleware):
    """Sorts once per question; filters the tools before each model call."""

    state_schema = RouterState

    def __init__(self, fallback: bool = True) -> None:
        super().__init__()
        self.classifier = chat_model(ROUTER).with_structured_output(Routes)
        if fallback:  # main model down: the backup sorts
            self.classifier = self.classifier.with_fallbacks(
                [chat_model(BACKUP).with_structured_output(Routes)])

    def before_agent(self, state, runtime) -> dict:
        try:
            found = self.classifier.invoke(
                [SystemMessage(ROUTER_PROMPT),
                 HumanMessage(transcript(state["messages"]))])
            routes = list(dict.fromkeys(found.routes)) if found else []
        # Fail open: every tool, never a question without its tool.
        except Exception as e:  # noqa: BLE001
            log.warning("router failed (%s); offering every tool",
                        type(e).__name__)
            routes = []
        if tools_for(routes) is None:
            routes = [GENERAL]
        return {ROUTE_KEY: routes}

    def wrap_model_call(self, request, handler):
        names = tools_for(request.state.get(ROUTE_KEY) or [])
        if names is None:
            return handler(request)
        return handler(request.override(tools=[
            t for t in request.tools if getattr(t, "name", "") in names]))
