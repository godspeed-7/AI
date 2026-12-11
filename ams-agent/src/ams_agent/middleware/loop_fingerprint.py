"""The loop fingerprint: the same tool call twice in one question isn't
run again, so a stuck model stops early, not at the step limit.

In:  LoopFingerprint(), right after the brakes (agent.py).
Out: a repeat gets the earlier result and a nudge instead of running;
     at MAX_REPEATS repeats the question ends with the fixed reply.

How: fingerprint = hash of the tool name + its inputs (lower case, no
punctuation, words sorted). Worked out from this question's messages,
so nothing is stored. Only settled results count, never an error (a
database that was down may be up); a write clears the list.

Watch out: exact repeats only; reworded searches: MAX_SEARCHES.
"""

import hashlib
import json
import logging
import re

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain.messages import AIMessage, HumanMessage, ToolMessage

from ams_agent.config import MAX_REPEATS
from ams_agent.middleware.budget import stop
from ams_agent.tools.records import CHANGES_DATA

log = logging.getLogger(__name__)

REPEAT = "repeat"  # in a skipped call's response_metadata
AGAIN = ("You already made this exact call for this question; its result"
         " is below. Don't call it again: change the inputs, or answer"
         " with what you have.\n\n")
TWIN = ("The same call is already in this step; use its result. Don't"
        " ask for the same call twice.")


def _clean(value):
    """Lower case, punctuation dropped, words sorted, in every string:
    "Leave carry-over, India" -> "carry india leave over"."""
    if isinstance(value, str):
        return " ".join(sorted(re.findall(r"\w+", value.lower())))
    if isinstance(value, dict):
        return {key: _clean(v) for key, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def fingerprint(call: dict) -> str:
    """The tool name + its cleaned inputs, hashed."""
    text = call["name"] + " " + json.dumps(_clean(call["args"]),
                                           sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def is_repeat(message) -> bool:
    """A tool result written here instead of running the tool."""
    return (isinstance(message, ToolMessage)
            and message.response_metadata.get(REPEAT, False))


def this_question(messages: list) -> list:
    """The messages after the last question."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return messages[i + 1:]
    return messages


def settled(messages: list) -> tuple[dict[str, ToolMessage], int]:
    """This question's finished calls (fingerprint -> result), and how
    many repeats were skipped."""
    calls, done, repeats = {}, {}, 0
    for m in this_question(messages):
        if isinstance(m, AIMessage):
            calls.update({c["id"]: c for c in m.tool_calls})
        elif is_repeat(m):
            repeats += 1
        elif isinstance(m, ToolMessage) and m.tool_call_id in calls:
            call = calls[m.tool_call_id]
            if call["name"] in CHANGES_DATA:
                done.clear()  # the data changed: earlier reads are old
            elif m.status != "error":  # an error may pass next time
                done[fingerprint(call)] = m
    return done, repeats


def twin_earlier(messages: list, call: dict) -> bool:
    """The same call asked for earlier in the same model reply."""
    for m in reversed(messages):
        if isinstance(m, AIMessage) and any(
                c["id"] == call["id"] for c in m.tool_calls):
            ids = [c["id"] for c in m.tool_calls]
            before = m.tool_calls[:ids.index(call["id"])]
            mine = fingerprint(call)
            return any(fingerprint(c) == mine for c in before)
    return False


class LoopFingerprint(AgentMiddleware):
    """Skips repeated calls; stops the question when they pile up."""

    def __init__(self, max_repeats: int = MAX_REPEATS) -> None:
        super().__init__()
        self.max_repeats = max_repeats

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime) -> dict | None:
        if settled(state["messages"])[1] >= self.max_repeats:
            return stop("repeated_calls")
        return None

    def wrap_tool_call(self, request, handler):
        call = request.tool_call
        if call["name"] in CHANGES_DATA:  # writes check repeats themselves
            return handler(request)
        messages = request.state["messages"]
        earlier = settled(messages)[0].get(fingerprint(call))
        if earlier is not None:
            text = AGAIN + earlier.text
        elif twin_earlier(messages, call):
            text = TWIN
        else:
            return handler(request)
        log.warning("loop fingerprint: %s repeated; not run", call["name"])
        return ToolMessage(text, tool_call_id=call["id"], name=call["name"],
                           response_metadata={REPEAT: True})
