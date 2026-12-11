"""A manager approves or rejects their team's leave, after a Confirm.

In:  get_requests_to_approve(); decide_leave_requests(decisions), the
     list the model fills in: [LR-0189 approve, LR-0192 reject].
Out: the pending requests waiting for the asker; then one Confirm for
     the whole list, and what was decided and what was skipped.

How: code checks each request (pending, theirs to decide, not their own)
-> one pause for Confirm (interrupt) -> one locked transaction that
checks again and moves the days: approve pending -> used, reject frees.

Watch out: not theirs and not found get the same reply, so IDs can't be
probed. No rejection reason: the data has no column for it.
"""

import json
from contextlib import closing
from datetime import date
from typing import Literal

from langchain.tools import ToolRuntime, tool
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from ams_agent.context import Context
from ams_agent.db import connect

STATUS = {"approve": "approved", "reject": "rejected"}
NOT_YOURS = ("not allowed: you can decide only requests waiting for your"
             " approval")
REQUEST = ("SELECT request_id, employee_id, leave_type, start_date,"
           " end_date, days, status, approver_id FROM leave_requests"
           " WHERE request_id = ?")


class LeaveDecision(BaseModel):
    """One request and what to do with it."""

    request_id: str = Field(description="The request's ID, e.g. LR-0189,"
                            " from get_requests_to_approve.")
    decision: Literal["approve", "reject"]


def _sort(con, approver: str, decisions: list[LeaveDecision]):
    """(the ones that can go ahead, each its row + decision; the skipped
    ones, each with why)."""
    ready, skipped, seen = [], [], set()
    for item in decisions:
        request_id = item.request_id.strip().upper()
        if request_id in seen:
            skipped.append({"request_id": request_id,
                            "reason": "listed twice; the first counts"})
            continue
        seen.add(request_id)
        row = con.execute(REQUEST, (request_id,)).fetchone()
        if (row is None or row["approver_id"] != approver
                or row["employee_id"] == approver):
            skipped.append({"request_id": request_id, "reason": NOT_YOURS})
        elif row["status"] != "pending":
            skipped.append({"request_id": request_id,
                            "reason": f"already {row['status']}"})
        else:
            ready.append({**dict(row), "decision": item.decision})
    return ready, skipped


def _line(r: dict) -> str:
    """'- Approve AMS-1023's annual leave, Mon 22 Dec to Wed 24 Dec 2026
    (3 working days)'; the app puts names next to the IDs."""
    start, end = (date.fromisoformat(r["start_date"]),
                  date.fromisoformat(r["end_date"]))
    days = r["days"]
    return (f"- **{r['decision'].title()}** {r['employee_id']}'s"
            f" {r['leave_type']} leave, {start:%a %d %b} to"
            f" {end:%a %d %b %Y} ({days:g} working day"
            f"{'s' if days != 1 else ''}), {r['request_id']}")


def _save(approver: str, decisions: list[LeaveDecision]) -> dict:
    """One transaction: check again, set each status, move the days."""
    with closing(connect(write=True)) as con:
        con.execute("BEGIN IMMEDIATE")  # locks out a second writer
        ready, skipped = _sort(con, approver, decisions)
        for r in ready:
            con.execute("UPDATE leave_requests SET status = ?"
                        " WHERE request_id = ? AND status = 'pending'",
                        (STATUS[r["decision"]], r["request_id"]))
            used = r["days"] if r["decision"] == "approve" else 0
            con.execute(
                "UPDATE leave_balances SET pending_days = pending_days - ?,"
                " used_days = used_days + ? WHERE employee_id = ?"
                " AND leave_year = ? AND leave_type = ?",
                (r["days"], used, r["employee_id"],
                 int(r["start_date"][:4]), r["leave_type"]))
        con.commit()
    # Production: the employee is told here (email or chat message).
    return {"decided": [{"request_id": r["request_id"],
                         "employee_id": r["employee_id"],
                         "status": STATUS[r["decision"]]} for r in ready],
            "skipped": skipped}


@tool
def get_requests_to_approve(runtime: ToolRuntime[Context]) -> str:
    """List the leave requests waiting for the signed-in manager's
    approval: pending requests from people who report to them, never
    their own (their own manager decides those). Each with the request
    ID, employee ID, leave type, dates, working days and when it was
    submitted. Use it when they ask what's waiting for them, or to find
    the IDs of requests they want to approve or reject."""
    who = runtime.context.employee_id
    with closing(connect()) as con:
        rows = [dict(r) for r in con.execute(
            "SELECT request_id, employee_id, leave_type, start_date,"
            " end_date, days, submitted_on FROM leave_requests"
            " WHERE approver_id = ? AND status = 'pending'"
            " AND employee_id != approver_id ORDER BY start_date", (who,))]
    if not rows:
        return json.dumps({"approver_id": who, "found": 0,
                           "note": "no leave requests waiting"})
    return json.dumps({"approver_id": who, "requests": rows})


@tool(parse_docstring=True)
def decide_leave_requests(runtime: ToolRuntime[Context],
                          decisions: list[LeaveDecision]) -> str:
    """Approve or reject leave requests waiting for the signed-in
    manager's approval.

    Put every decision they asked for in this one call. Code checks each
    request, then the manager sees the whole list and confirms or
    cancels it; nothing changes without their yes. Call it straight
    away: don't ask them to confirm first yourself. Returns what was
    decided and anything skipped (not theirs to decide, or already
    decided).

    Args:
        decisions: One entry per request: its ID and approve or reject.
    """
    who = runtime.context.employee_id
    with closing(connect()) as con:  # read-only: just the checks
        ready, skipped = _sort(con, who, decisions)
    if not ready:  # nothing they may decide: no question
        return json.dumps({"decided": [], "skipped": skipped})
    count = len(ready)
    # Outside any try: the pause is an exception LangGraph must get. On
    # the reply the tool runs again from the top, the checks too.
    answer = interrupt({
        "action": "decide_leave_requests",
        "summary": (f"Decide {count} leave request{'s' * (count != 1)}:\n"
                    + "\n".join(_line(r) for r in ready)),
        "warning": "",
    })
    if not (isinstance(answer, dict) and answer.get("confirmed")):
        return json.dumps({"cancelled": "the manager cancelled it; nothing"
                           " was changed", "skipped": skipped})
    result = _save(who, decisions)
    result["skipped"] = skipped + [s for s in result["skipped"]
                                   if s not in skipped]
    return json.dumps(result)
