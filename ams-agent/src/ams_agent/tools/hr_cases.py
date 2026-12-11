"""A person takes over: an HR case, opened and closed after a Confirm.

In:  hand_to_hr(topic, summary) for anyone; get_open_cases() and
     close_hr_case(case_id, resolution) for People Operations.
Out: the case ID ("HRC-0001"), or the same case already open; the open
     cases, oldest first; or "cancelled", or why it can't be done.

How: the employee sees exactly what HR will get -> Confirm (interrupt)
-> one row in hr_cases. HR works the queue: list, then close with a note
(Confirm again). Typed values go back in before saving: HR needs them.

Watch out: no notification is sent (production: email or Slack to the
queue). Nobody closes their own case.
"""

import json
from contextlib import closing
from typing import Literal

from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command, interrupt

from ams_agent.config import TODAY
from ams_agent.context import Context, Role
from ams_agent.db import connect
from ams_agent.permissions import NOT_ALLOWED
from ams_agent.pii import VAULT_KEY, hide, restore

MAX_CASE_CHARS = 1000  # a summary or a resolution, not a document


def _real(text: str, runtime: ToolRuntime) -> str:
    """The model's text with this chat's typed values put back."""
    return restore(text.strip(), runtime.state.get(VAULT_KEY) or {})


def _same_open(con, who: str, topic: str, text: str) -> dict | None:
    """The same case, already open: asking twice opens it once."""
    row = con.execute("SELECT case_id, topic, status, opened_on FROM hr_cases"
                      " WHERE employee_id = ? AND topic = ? AND summary = ?"
                      " AND status = 'open'", (who, topic, text)).fetchone()
    return dict(row) if row else None


def _next_id(con) -> str:
    last = con.execute("SELECT MAX(CAST(SUBSTR(case_id, 5) AS INTEGER))"
                       " FROM hr_cases").fetchone()[0] or 0
    return f"HRC-{last + 1:04d}"


@tool(parse_docstring=True)
def hand_to_hr(runtime: ToolRuntime[Context],
               topic: Literal["pay_and_benefits", "leave", "records",
                              "employee_relations", "other"],
               summary: str) -> str:
    """Open a case with People Operations, so a person takes over.

    Use it when the employee asks to talk to someone in HR, or when they
    need something you can't do or answer with your tools. They see
    exactly what HR will get and confirm or cancel it; nothing is sent
    without their yes. Call it straight away: don't ask them to confirm
    first yourself.

    Args:
        topic: Which HR queue: pay_and_benefits, leave, records (profile
            and document changes), employee_relations (complaints,
            concerns about colleagues or managers) or other.
        summary: What they need, in two or three sentences, in their own
            words where possible; include what you already found.
    """
    if not summary.strip() or len(summary) > MAX_CASE_CHARS:
        return json.dumps({"error": "the summary must be 1 to"
                           f" {MAX_CASE_CHARS} characters"})
    who = runtime.context.employee_id
    text = _real(summary, runtime)
    with closing(connect()) as con:
        if found := _same_open(con, who, topic, text):
            return json.dumps({"already_open": found})
    answer = interrupt({
        "action": "hand_to_hr",
        "summary": (f"Send this to People Operations ({topic} queue) as"
                    f" a case from {who}:\n\n> {text}"),
        "warning": "",
    })
    if not (isinstance(answer, dict) and answer.get("confirmed")):
        return json.dumps({"cancelled": "the employee cancelled it;"
                           " nothing was sent"})
    with closing(connect(write=True)) as con:
        con.execute("BEGIN IMMEDIATE")  # one writer numbers the case
        if found := _same_open(con, who, topic, text):  # sent meanwhile
            con.rollback()
            return json.dumps({"already_open": found})
        case_id = _next_id(con)
        con.execute("INSERT INTO hr_cases (case_id, employee_id, topic,"
                    " summary, status, opened_on) VALUES"
                    " (?, ?, ?, ?, 'open', ?)",
                    (case_id, who, topic, text, TODAY.isoformat()))
        con.commit()
    # Production: the case goes to the HR case system and its queue is
    # told (email or Slack); ours waits for HR to look.
    return json.dumps({"opened": {"case_id": case_id, "topic": topic,
                                  "status": "open",
                                  "opened_on": TODAY.isoformat()},
                       "note": "People Operations will contact them"})


@tool
def get_open_cases(runtime: ToolRuntime[Context]) -> str | Command:
    """List the open HR cases, oldest first, for People Operations: each
    with the case ID, the employee who opened it, topic, summary, when
    it was opened and how many days it has been open. Use it when they
    ask what cases are open or waiting, or to find a case's ID."""
    if Role.HR not in runtime.context.roles:  # offered to HR only;
        return json.dumps({"error": NOT_ALLOWED})  # checked again
    with closing(connect()) as con:
        rows = [dict(r) for r in con.execute(
            "SELECT case_id, employee_id, topic, summary, opened_on"
            " FROM hr_cases WHERE status = 'open'"
            " ORDER BY opened_on, case_id")]
    if not rows:
        return json.dumps({"found": 0, "note": "no open cases"})
    # Summaries keep what was typed (phone numbers...): hidden again
    # before the model reads them, put back on the screen as usual.
    vault = runtime.state.get(VAULT_KEY) or {}
    for r in rows:
        r["summary"], vault = hide(r["summary"], vault)
        r["days_open"] = (TODAY - TODAY.fromisoformat(r["opened_on"])).days
    reply = json.dumps({"open_cases": rows})
    if vault == (runtime.state.get(VAULT_KEY) or {}):
        return reply
    return Command(update={VAULT_KEY: vault, "messages": [ToolMessage(
        reply, name="get_open_cases", tool_call_id=runtime.tool_call_id)]})


@tool(parse_docstring=True)
def close_hr_case(runtime: ToolRuntime[Context], case_id: str,
                  resolution: str) -> str:
    """Close an open HR case with what was done, for People Operations.

    They see the case and the resolution and confirm or cancel; nothing
    changes without their yes. Call it straight away: don't ask them to
    confirm first yourself.

    Args:
        case_id: The case's ID, e.g. HRC-0001, from get_open_cases.
        resolution: What was done or decided, in a sentence or two.
    """
    context = runtime.context
    if Role.HR not in context.roles:
        return json.dumps({"error": NOT_ALLOWED})
    if not resolution.strip() or len(resolution) > MAX_CASE_CHARS:
        return json.dumps({"error": "the resolution must be 1 to"
                           f" {MAX_CASE_CHARS} characters"})
    case_id = case_id.strip().upper()
    with closing(connect()) as con:
        case = con.execute("SELECT * FROM hr_cases WHERE case_id = ?",
                           (case_id,)).fetchone()
    if case is None:
        return json.dumps({"error": f"no case {case_id}"})
    if case["status"] != "open":
        return json.dumps({"error": f"{case_id} is already {case['status']}"})
    if case["employee_id"] == context.employee_id:
        return json.dumps({"error": "you can't close your own case:"
                           " another People Operations member does"})
    text = _real(resolution, runtime)
    answer = interrupt({
        "action": "close_hr_case",
        "summary": (f"Close {case_id} from {case['employee_id']}"
                    f" ({case['topic']}):\n\n> {case['summary']}\n\n"
                    f"Resolution: {text}"),
        "warning": "",
    })
    if not (isinstance(answer, dict) and answer.get("confirmed")):
        return json.dumps({"cancelled": "cancelled; the case stays open"})
    with closing(connect(write=True)) as con:
        con.execute("BEGIN IMMEDIATE")
        changed = con.execute(
            "UPDATE hr_cases SET status = 'closed', closed_on = ?,"
            " closed_by = ?, resolution = ? WHERE case_id = ?"
            " AND status = 'open'",
            (TODAY.isoformat(), context.employee_id, text, case_id)).rowcount
        con.commit()
    if not changed:  # closed by someone else meanwhile
        return json.dumps({"error": f"{case_id} was closed meanwhile"})
    # Production: the employee is told here that their case is closed.
    return json.dumps({"closed": {"case_id": case_id, "status": "closed",
                                  "closed_on": TODAY.isoformat()}})
