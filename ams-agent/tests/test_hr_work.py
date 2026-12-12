"""HR's department-wide work in the chat agent: the to-do list and the
bigger budget, for HR only; everyone else's questions don't change.

Scripted models, no API calls.
"""

from conftest import Chat, answer, calls

from ams_agent.config import MAX_MODEL_CALLS, MAX_TOOL_CALLS
from ams_agent.middleware.budget import stopped_by
from ams_agent.tools.departments import DEPARTMENTS

HR = "AMS-1005"  # People Operations' head
TODOS = [{"content": f"Review {d}", "status": "pending"}
         for d in DEPARTMENTS]


def system_prompt(main) -> str:
    """The system prompt of the model's first call."""
    return main.seen[0][0].text


def test_hr_gets_the_to_do_list(models):
    main = models[0]
    hr = Chat(main, who=HR)
    hr.ask("Prepare the year-end review",
           calls(("write_todos", {"todos": TODOS})), answer())
    assert "write_todos" in system_prompt(main)
    assert hr.state()["todos"] == TODOS  # kept with the chat


def test_others_dont(chat):
    chat.ask("Prepare the year-end review",
             calls(("write_todos", {"todos": TODOS})), answer())
    assert "write_todos" not in system_prompt(chat.main)
    assert not chat.state().get("todos")
    assert chat.tool_results()[0].status == "error"  # not offered


def test_hr_may_take_more_model_calls(models):
    hr = Chat(models[0], who=HR)
    steps = [calls((name, {"department": d})) for d in DEPARTMENTS
             for name in ("get_department_leave", "get_department_claims")]
    assert len(steps) > MAX_MODEL_CALLS
    hr.ask("Leave for every department", *steps, answer())
    assert stopped_by(hr.new[-1]) is None
    assert hr.new[-1].text == "Done."


def test_hr_may_make_more_tool_calls(models):
    hr = Chat(models[0], who=HR)
    every = [(name, {"department": d}) for d in [*DEPARTMENTS, "All"]
             for name in ("get_department_leave", "get_department_claims")]
    every += [("get_profile", {"employee": f"AMS-{n}"})
              for n in range(1001, 1005)]
    assert len(every) > MAX_TOOL_CALLS
    hr.ask("Leave and claims for every department", calls(*every),
           answer())
    statuses = [m.status for m in hr.tool_results()]
    assert statuses == ["success"] * len(every)
