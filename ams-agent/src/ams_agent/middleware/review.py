"""A second look at each draft answer, before the person sees it.

In:  AnswerReview(), in the agent's middleware (agent.py).
Out: nothing if approved; else a note sends the draft back to the model.

How: code first checks every number against the tool results
(number_check.py); then a fresh model call sees the question, tool
results and draft (never the agent's reasoning) and returns
ReviewVerdict. A helper's reply is a claim; its lookups are evidence.

Watch out: at most REVIEW_ROUNDS send-backs (HR_REVIEW_ROUNDS for HR);
numbers still not found then are listed under the answer; fails open.
"""

import logging
from itertools import pairwise
from typing import Annotated, NotRequired

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    hook_config,
)
from langchain.agents.middleware.types import PrivateStateAttr
from langchain.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.channels.untracked_value import UntrackedValue
from pydantic import BaseModel, ConfigDict, Field

# As REVIEW_MODEL: REVIEWER here is the name on the reviewer's notes.
from ams_agent.config import (
    BACKUP,
    HR_REVIEW_ROUNDS,
    REVIEW_EARLIER_TURNS,
    REVIEW_ROUNDS,
    TODAY,
)
from ams_agent.config import REVIEWER as REVIEW_MODEL
from ams_agent.middleware.budget import for_hr
from ams_agent.middleware.resilience import answered_by
from ams_agent.models import chat_model
from ams_agent.number_check import not_found
from ams_agent.prompts import REVIEW_NUMBERS_CHECKED, REVIEW_PROMPT

log = logging.getLogger(__name__)

REVIEWER = "reviewer"  # names the notes the reviewer adds
EMPTY_REPLY = ("Sorry, I couldn't put an answer together. Please ask again,"
               " or contact People Operations.")



class ReviewVerdict(BaseModel):
    # Claude's structured output keeps this order for required fields:
    # the working (notes) is written first, before the verdict, and kept
    # out of the problem lists (which send the draft back).
    model_config = ConfigDict(json_schema_extra={
        "required": ["notes", "approved", "missing", "unsupported"]})
    notes: str = Field(default="", description=(
        "Your working, briefly: what you checked and found. Problems go"
        " in missing or unsupported, not here"))
    approved: bool = Field(description="True if the draft can go out as is")
    missing: list[str] = Field(default_factory=list, description=(
        "Real problems only: what should still be looked up"))
    unsupported: list[str] = Field(default_factory=list, description=(
        "Real problems only: claims the results don't back"))


class ReviewState(AgentState):
    run_reviews: NotRequired[Annotated[int, UntrackedValue,
                                       PrivateStateAttr]]


def is_question(message) -> bool:
    """A message the person wrote: not a reviewer's note, not the chat's
    summary (lc_source)."""
    return (isinstance(message, HumanMessage) and message.name != REVIEWER
            and not message.additional_kwargs.get("lc_source"))


def turns(messages: list) -> list[list]:
    """The chat in turns, each from a question to the next. A part
    before the first question (e.g. the summary) is a turn of its own."""
    starts = [i for i, m in enumerate(messages) if is_question(m)]
    bounds = sorted({0, *starts, len(messages)})
    return [messages[a:b] for a, b in pairwise(bounds)]


HELPER = "helper"  # tools/helper.py: its reply, and its lookups
CALCULATOR = "calculate"  # tools/calculator.py: the sums worked out
# Each tool result the reviewer sees: the tools' own output cap (a cut
# below it hid rows, and the reviewer called them unsupported).
SHOWN = 8000


def lookups(turn: list) -> list[str]:
    """A turn's tool results, each cut to SHOWN characters. A helper's
    reply is marked as a claim, followed by its own lookups."""
    found = []
    for m in turn:
        if not isinstance(m, ToolMessage):
            continue
        if m.name != HELPER:
            found.append(f"{m.name}: {m.text[:SHOWN]}")
            continue
        found.append(f"helper (another agent's reply: a claim, not"
                     f" evidence): {m.text[:SHOWN]}")
        found += [f"helper looked up {lookup[:SHOWN]}"
                  for lookup in m.artifact or []]
    return found


def number_sources(messages: list, about: str) -> list[str]:
    """Where an answer's numbers may come from: every tool result in the
    chat (a helper's lookups, not its reply; the sums the calculator
    worked out, not the ones it refused), what the person wrote, the
    chat's summary (it holds the summarised lookups), who they are and
    today's date. Never a reviewer's note or an earlier answer."""
    sources = [about, f"{TODAY.isoformat()} {TODAY:%d %B %Y}"]
    for m in messages:
        if isinstance(m, ToolMessage):
            sources += ((m.artifact or []) if m.name in (HELPER, CALCULATOR)
                        else [m.text])
        elif isinstance(m, HumanMessage) and not is_review_note(m):
            sources.append(m.text)
    return sources


def with_unchecked(draft: AIMessage, numbers: list[str]) -> AIMessage:
    """The draft, with the numbers no tool gave listed under it."""
    return draft.model_copy(update={"content": (
        f"{draft.text.rstrip()}\n\nNot found in the records, so check"
        f" before using: {', '.join(numbers)}.")})


def this_run(messages: list) -> tuple[str, list[str], str]:
    """The person's last question, this run's tool results, the draft."""
    turn = turns(messages)[-1] if messages else []
    question = turn[0].text if turn else ""
    return question, lookups(turn), messages[-1].text if messages else ""


def earlier_chat(messages: list) -> str:
    """The last REVIEW_EARLIER_TURNS turns before this question: each
    question, what was looked up, and the final answer."""
    lines = []
    for turn in turns(messages)[:-1][-REVIEW_EARLIER_TURNS:]:
        first = turn[0]
        if is_question(first):
            lines.append(f"Employee: {first.text}")
        elif isinstance(first, HumanMessage):  # the chat's summary
            lines.append(f"Summary of the chat before: {first.text[:3000]}")
        lines += [f"Looked up: {result}" for result in lookups(turn)]
        answer = next((m.text.strip() for m in reversed(turn)
                       if isinstance(m, AIMessage) and not m.tool_calls
                       and m.text.strip()), "")
        if answer:
            lines.append(f"Assistant: {answer}")
    return "\n".join(lines)


def is_review_note(message) -> bool:
    return isinstance(message, HumanMessage) and message.name == REVIEWER


class AnswerReview(AgentMiddleware):
    """After a final draft (no tool calls): review it, maybe once more."""

    state_schema = ReviewState

    def __init__(self, about_asker=None) -> None:
        super().__init__()
        # json_schema: Claude's structured output, always valid against
        # ReviewVerdict (forced tool calls once gave a malformed list).
        self.reviewer = chat_model(REVIEW_MODEL).with_structured_output(
            ReviewVerdict, method="json_schema")
        self.about_asker = about_asker  # context -> the asker's line

    def before_agent(self, state, runtime) -> dict:
        return {"run_reviews": 0}

    @hook_config(can_jump_to=["model", "end"])
    def after_model(self, state, runtime) -> dict | None:
        draft = state["messages"][-1]
        if not isinstance(draft, AIMessage) or draft.tool_calls:
            return None  # not a final draft
        rounds = state.get("run_reviews", 0)
        hr = for_hr(runtime)
        limit = HR_REVIEW_ROUNDS if hr else REVIEW_ROUNDS
        if not draft.text.strip():  # empty: one more try, then a fixed reply
            if rounds < limit:
                return self.again(rounds, "Your reply was empty: answer the"
                                  " employee's question.")
            return {"messages": [AIMessage(EMPTY_REPLY, name=REVIEWER)],
                    "jump_to": "end"}
        # Every number from a tool: checked in code, any model's draft.
        about = self.about_asker(runtime.context) if self.about_asker else ""
        unchecked = not_found(draft.text,
                              number_sources(state["messages"], about))
        if unchecked and rounds < limit:
            return self.again(rounds, (
                "Fix your draft, then write your full answer again. They"
                " never see this note, so don't mention it. These numbers"
                " are in no tool result: " + ", ".join(unchecked) + "."
                " Use only numbers the tools gave: work out a sum or day"
                " count with calculate"
                + (' (the department tools give the whole company\'s'
                   ' totals with "All")' if hr else "")
                + ", or leave the number out."))
        if unchecked:
            return {"messages": [with_unchecked(draft, unchecked)]}
        if rounds >= limit or answered_by(draft) == BACKUP.name:
            return None
        verdict = self.review(state["messages"], runtime)
        if verdict is None or verdict.approved or not (
                verdict.missing or verdict.unsupported):
            return None
        note = ("Fix your draft, then write your full answer again for the"
                " employee. They never see this note, so don't mention it"
                " or a re-check. To fix:")
        if verdict.missing:
            note += " look up " + "; ".join(verdict.missing) + "."
        if verdict.unsupported:
            note += (" Only state what the results back; unsupported: "
                     + "; ".join(verdict.unsupported) + ".")
        return self.again(rounds, note)

    def again(self, rounds: int, note: str) -> dict:
        return {"messages": [HumanMessage(note, name=REVIEWER)],
                "run_reviews": rounds + 1, "jump_to": "model"}

    def review(self, messages: list, runtime) -> ReviewVerdict | None:
        question, results, draft = this_run(messages)
        about = self.about_asker(runtime.context) if self.about_asker else ""
        evidence = "\n".join(results) or "(no tools were used)"
        earlier = earlier_chat(messages)
        earlier = (f"<earlier_chat>\n{earlier}\n</earlier_chat>\n"
                   if earlier else "")
        try:
            return self.reviewer.invoke([
                SystemMessage(f"{REVIEW_PROMPT}\n{REVIEW_NUMBERS_CHECKED}"),
                HumanMessage(f"<employee>{about}</employee>\n{earlier}"
                             f"<question>{question}</question>\n"
                             f"<tool_results>\n{evidence}\n</tool_results>"
                             f"\n<draft>{draft}</draft>")])
        # Fail open: a broken review must not hold every answer back.
        except Exception as e:  # noqa: BLE001
            log.warning("review failed (%s); the draft goes out",
                        type(e).__name__)
            return None
