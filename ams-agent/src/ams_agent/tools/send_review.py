"""Sending the year-end review: each department head gets their own.

In:  send_department_review(departments), HR only; "All" = all six.
Out: the message IDs sent, those already sent, or "cancelled"; the
     messages go to the outbox table, one per department and year.

How: code writes each message from the department tools' numbers
(departments.py), never the model -> HR sees every recipient and
message -> Confirm (interrupt) -> one transaction into the outbox.

Watch out: no email leaves (production: the company's mail service,
from the outbox). A resumed run rebuilds the messages from the data,
so a change made while HR decides would go out changed. Sent once per
year: a department already sent is skipped, not sent again.
"""

import json
from contextlib import closing
from typing import Literal

from langchain.tools import ToolRuntime, tool
from langgraph.types import interrupt

from ams_agent.config import TODAY
from ams_agent.context import Context, Role
from ams_agent.db import connect, find_employee
from ams_agent.permissions import NOT_ALLOWED
from ams_agent.tools.departments import (
    ALL,
    DEPARTMENTS,
    YEAR_END,
    Department,
    claims_review,
    leave_review,
)

KIND = "year_end_review"
SHOWN_PEOPLE = 5  # people losing the most days, in a head's message
SHOWN_CLAIMS = 10  # claims breaking a rule, in a head's message


def _day(d) -> str:
    return f"{d.day} {d:%B %Y}"


def message(department: str) -> dict | None:
    """One head's message, written by code from the department tools'
    numbers; None if the department has no head."""
    leave, claims = leave_review(department), claims_review(department)
    head = find_employee(leave["head"]) if leave["head"] else None
    if head is None:
        return None
    totals, broken = leave["totals"], claims["breaking_rules"]
    most = ", ".join(f"{r['employee_id']} ({r['lost']})"
                     for r in leave["most_days_lost"]["rows"][:SHOWN_PEOPLE])
    lines = [
        f"Hello {head['name']},",
        "",
        f"People Operations' year-end review of {department}, as of"
        f" {_day(TODAY)}.",
        "",
        f"Leave: {totals['people_losing_days']} of {leave['people']}"
        f" people would lose {totals['days_lost']:,} days on"
        f" {_day(YEAR_END)}, if nothing more is booked (Employee 4.4,"
        f" 5.4); {totals['days_carried_over']:,} days carry over."
        f" {totals['people_settled_on_leaving']} people leaving are paid"
        " out instead. Pending leave requests:"
        f" {leave['pending_requests']['count']}.",
    ]
    if most:
        lines.append(f"Most days to lose: {most}.")
    breaks = "breaks" if broken["claims"] == 1 else "break"
    lines += ["", f"Expense claims this year: {claims['claims']:,};"
              f" {broken['claims']} {breaks} a Finance Handbook rule."]
    lines += [f"- {b['claim_id']} ({b['employee_id']}):"
              f" {b['rule'].replace('_', ' ')}, {b['section']}"
              for b in broken["rows"][:SHOWN_CLAIMS]]
    if broken["claims"] > SHOWN_CLAIMS:
        lines.append(f"- and {broken['claims'] - SHOWN_CLAIMS} more")
    lines += [
        f"Unpaid claims: {claims['unpaid']['count']}.",
        "",
        "Please remind your team to plan their leave before"
        f" {_day(YEAR_END)}, and look at the claims above.",
        "",
        "People Operations",
    ]
    return {"department": department, "to": head["employee_id"],
            "to_name": head["name"],
            "subject": f"Year-end review {TODAY.year}: {department}",
            "body": "\n".join(lines)}


def _sent(con, department: str, to: str) -> str | None:
    """The message ID if this year's review already went to them."""
    row = con.execute("SELECT message_id FROM outbox WHERE kind = ? AND"
                      " year = ? AND department = ? AND to_employee = ?",
                      (KIND, TODAY.year, department, to)).fetchone()
    return row[0] if row else None


def _next_id(con) -> str:
    last = con.execute("SELECT MAX(CAST(SUBSTR(message_id, 5) AS INTEGER))"
                       " FROM outbox").fetchone()[0] or 0
    return f"MSG-{last + 1:04d}"


def _shown(m: dict) -> str:
    """One message as HR sees it before Confirm."""
    body = "\n".join(f"> {line}" for line in m["body"].splitlines())
    return (f"**To:** {m['to_name']} ({m['to']}), head of"
            f" {m['department']}  \n**Subject:** {m['subject']}\n\n{body}")


@tool(parse_docstring=True)
def send_department_review(
        runtime: ToolRuntime[Context],
        departments: list[Department | Literal["All"]]) -> str:
    """Send the year-end review to department heads, for People
    Operations: each head gets their own department's leave and claims
    results, written from the department tools' numbers.

    HR sees every recipient and message and confirms or cancels; nothing
    is sent without their yes. Call it straight away when they ask to
    send the review: don't ask them to confirm first yourself. A
    department already sent this year is not sent again.

    Args:
        departments: The departments whose heads get the review, e.g.
            ["Sales"]; ["All"] for every department.
    """
    if Role.HR not in runtime.context.roles:  # offered to HR only;
        return json.dumps({"error": NOT_ALLOWED})  # checked again
    unknown = [d for d in departments if d not in (*DEPARTMENTS, ALL)]
    if unknown or not departments:
        return json.dumps({"error": f"Unknown department {unknown}. Use"
                           f" some of: {', '.join(DEPARTMENTS)}; or {ALL}."})
    chosen = DEPARTMENTS if ALL in departments else sorted(set(departments))
    messages, no_head = [], []
    for department in chosen:
        if m := message(department):
            messages.append(m)
        else:
            no_head.append(department)
    with closing(connect()) as con:
        already = {m["department"]: {"message_id": found, "to": m["to"]}
                   for m in messages
                   if (found := _sent(con, m["department"], m["to"]))}
    to_send = [m for m in messages if m["department"] not in already]
    result = {**({"already_sent": already,
                  "rule": "a head gets their review once a year; one"
                          " already sent is not sent again"}
                 if already else {}),
              **({"no_head": no_head} if no_head else {})}
    if not to_send:
        return json.dumps({"sent": [], "count": 0, **result})
    answer = interrupt({
        "action": "send_department_review",
        "summary": (f"Send the year-end review to {len(to_send)}"
                    " department head(s):\n\n"
                    + "\n\n---\n\n".join(_shown(m) for m in to_send)),
        "warning": ("Already sent this year, not sent again: "
                    + ", ".join(f"{d} ({a['message_id']})"
                                for d, a in already.items())
                    if already else ""),
    })
    if not (isinstance(answer, dict) and answer.get("confirmed")):
        return json.dumps({"cancelled": "HR cancelled it; nothing was"
                           " sent", **result})
    sent = []
    with closing(connect(write=True)) as con:
        con.execute("BEGIN IMMEDIATE")  # one writer numbers the messages
        for m in to_send:
            if found := _sent(con, m["department"], m["to"]):  # meanwhile
                result.setdefault("already_sent", {})[m["department"]] = {
                    "message_id": found, "to": m["to"]}
                continue
            message_id = _next_id(con)
            con.execute(
                "INSERT INTO outbox (message_id, kind, year, department,"
                " to_employee, subject, body, sent_on, sent_by) VALUES"
                " (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (message_id, KIND, TODAY.year, m["department"], m["to"],
                 m["subject"], m["body"], TODAY.isoformat(),
                 runtime.context.employee_id))
            sent.append({"message_id": message_id,
                         "department": m["department"], "to": m["to"]})
        con.commit()
    # Production: the mail service picks these up from the outbox.
    return json.dumps({"sent": sent, "count": len(sent), **result,
                       "note": "in the outbox; no email service here"})
