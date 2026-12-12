"""The helper: a fresh context, the asker's permissions (narrower only,
never wider), no writes, its own budget, a short reply.

Scripted models (the agent and its helpers share one list of replies,
in the order they are called), no API calls.
"""

import json

import pytest
from conftest import ANANYA, Chat, answer, calls

import ams_agent.tools.helper as helper_mod
from ams_agent.config import HELPER_MAX_CHARS, HELPER_MAX_MODEL_CALLS
from ams_agent.context import context_for
from ams_agent.permissions import NOT_ALLOWED
from ams_agent.tools.helper import helper_tools

HR = "AMS-1005"  # People Operations' head
BRIEF = "How many people in Sales lose leave days? Reply with the number."
SALES = ("get_department_leave", {"department": "Sales"})


@pytest.fixture
def main(models, monkeypatch):
    """The scripted model, also behind every helper."""
    monkeypatch.setattr(helper_mod, "chat_model",
                        lambda *a, **k: models[0])
    return models[0]


def test_a_helper_starts_fresh_and_its_reply_comes_back(main):
    hr = Chat(main, who=HR)
    hr.ask("Year-end review",
           calls(("get_profile", {})),
           calls(("helper", {"brief": BRIEF})),
           calls(SALES), answer("70 people in Sales."),  # the helper
           answer())
    helper_first_call = main.seen[2]
    assert [m.type for m in helper_first_call] == ["system", "human"]
    assert helper_first_call[1].text == BRIEF  # not the chat so far
    assert hr.tool_results()[1].content == "70 people in Sales."
    helper_steps = main.seen[3]
    assert '"people_losing_days"' in helper_steps[-1].text  # HR may read


def test_its_tools_are_the_askers_reads_only():
    names = {t.name for t in helper_tools(context_for(HR), None)}
    assert {"get_department_leave", "get_profile"} <= names
    assert not names & {"submit_leave_request", "decide_leave_requests",
                        "close_hr_case", "helper", "write_todos"}
    ananya = {t.name for t in helper_tools(context_for(ANANYA), None)}
    assert "get_department_leave" not in ananya


def test_the_model_may_narrow_the_tools_never_widen_them(main):
    narrowed = helper_tools(context_for(HR), ["get_profile"])
    assert [t.name for t in narrowed] == ["get_profile"]
    hr = Chat(main, who=HR)
    hr.ask("Book leave for Sales",
           calls(("helper", {"brief": BRIEF,
                             "tools": ["submit_leave_request"]})),
           answer())
    error = json.loads(hr.tool_results()[0].content)["error"]
    assert error.startswith("Not a helper tool: submit_leave_request")


def test_only_hr_may_use_it(chat, main):
    chat.ask("Year-end review", calls(("helper", {"brief": BRIEF})),
             answer())
    result = chat.tool_results()[0]
    assert NOT_ALLOWED in result.content
    assert len(main.seen) == 2  # no helper ran


def test_a_helper_stops_at_its_own_budget(main):
    hr = Chat(main, who=HR)
    hr.ask("Year-end review",
           calls(("helper", {"brief": BRIEF})),
           *[calls(SALES) for _ in range(HELPER_MAX_MODEL_CALLS)],
           answer())
    assert len(main.seen) == 1 + HELPER_MAX_MODEL_CALLS + 1
    assert hr.new[-1].text == "Done."  # the agent carries on


def test_a_long_reply_is_cut(main):
    hr = Chat(main, who=HR)
    hr.ask("Year-end review",
           calls(("helper", {"brief": BRIEF})), answer("x" * 5000),
           answer())
    reply = hr.tool_results()[0].content
    assert len(reply) < HELPER_MAX_CHARS + 50
    assert reply.endswith("[cut: the reply was too long]")
