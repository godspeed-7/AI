"""The policy engine, the audit log and sending the review: every call
allowed, paused for Confirm or denied, and each one logged.

Scripted models, a copy of the database, no API calls.
"""

import sqlite3
from contextlib import closing

import pytest
from conftest import Chat, answer, calls

from ams_agent import audit
from ams_agent.context import context_for
from ams_agent.db import connect
from ams_agent.policy import LEVELS, Decision, decide
from ams_agent.tools.departments import claims_review, leave_review
from ams_agent.tools.records import TOOLS
from ams_agent.tools.send_review import message

HR = "AMS-1005"  # People Operations' head
SEND = ("send_department_review", {"departments": ["Sales"]})


def outbox() -> list[dict]:
    with closing(connect()) as con:
        return [dict(r) for r in con.execute("SELECT * FROM outbox")]


def paused(chat: Chat) -> dict:
    """What the person is asked to confirm."""
    return chat.agent.get_state(chat.config).interrupts[0].value


def test_every_tool_has_a_level():
    assert {t.name for t in TOOLS} | {"write_todos"} == set(LEVELS)


def test_unknown_or_not_for_your_roles_is_denied(hr_db):
    ananya, hr = context_for("AMS-1015"), context_for(HR)
    assert decide(hr, "drop_table")[0] is Decision.DENY
    assert decide(ananya, "send_department_review")[0] is Decision.DENY
    assert decide(hr, "send_department_review")[0] is Decision.ASK
    assert decide(ananya, "get_profile")[0] is Decision.ALLOW


def test_a_denied_call_never_runs_and_is_logged(chat):
    chat.ask("Send the review", calls(SEND), answer("I can't."))
    assert chat.tool_results()[0].status == "error"
    assert outbox() == []
    [row] = audit.rows()
    assert (row["employee_id"], row["tool"], row["decision"],
            row["outcome"]) == ("AMS-1015", "send_department_review",
                                "deny", "denied: not for the asker's roles")


def test_an_allowed_call_is_logged_with_its_inputs(chat):
    chat.ask("My leave?", calls(("get_leave_balance", {})), answer("7."))
    [row] = audit.rows()
    assert (row["decision"], row["outcome"], row["inputs"]) == (
        "allow", "done", "{}")
    assert row["chat_id"] == chat.config["configurable"]["thread_id"]


def test_the_log_cant_be_changed(chat):
    chat.ask("My leave?", calls(("get_leave_balance", {})), answer("7."))
    with closing(audit.connect()) as con:
        for sql in ("UPDATE audit SET decision = 'deny'",
                    "DELETE FROM audit"):
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                con.execute(sql)
    assert len(audit.rows()) == 1


def test_the_message_is_written_by_code_from_the_tools(hr_db):
    m = message("Sales")
    leave, claims = leave_review("Sales"), claims_review("Sales")
    assert m["to"] == leave["head"] == "AMS-1003"
    totals = leave["totals"]
    assert (f"{totals['people_losing_days']} of {leave['people']} people"
            f" would lose {totals['days_lost']:,} days") in m["body"]
    for claim in claims["breaking_rules"]["rows"][:10]:
        assert claim["claim_id"] in m["body"]


def test_hr_sees_every_message_then_it_is_sent_once(models):
    hr = Chat(models[0], who=HR)
    hr.ask("Send the review to Sales", calls(SEND))
    ask = paused(hr)
    assert ask["action"] == "send_department_review"
    assert message("Sales")["subject"] in ask["summary"]
    assert outbox() == []  # nothing before the yes
    hr.confirm(True, answer("Sent."))
    [sent] = outbox()
    assert (sent["department"], sent["to_employee"], sent["sent_by"]) == (
        "Sales", "AMS-1003", HR)
    assert [(r["decision"], r["outcome"]) for r in audit.rows()] == [
        ("ask", "waiting for Confirm"), ("ask", "done")]
    # Asked again: already sent, nothing asked, nothing sent twice.
    hr.ask("Send it again", calls(SEND), answer("Already sent."))
    assert '"already_sent"' in hr.tool_results()[0].text
    assert not hr.agent.get_state(hr.config).interrupts
    assert len(outbox()) == 1


def test_cancel_sends_nothing(models):
    hr = Chat(models[0], who=HR)
    hr.ask("Send the review to Sales", calls(SEND))
    hr.confirm(False, answer("Not sent."))
    assert outbox() == []
    assert audit.rows()[-1]["outcome"] == "cancelled"


def test_all_means_every_head(models):
    hr = Chat(models[0], who=HR)
    hr.ask("Send everyone's review",
           calls(("send_department_review", {"departments": ["All"]})))
    assert paused(hr)["summary"].count("**To:**") == 6
    hr.confirm(True, answer("Sent."))
    assert len({m["to_employee"] for m in outbox()}) == 6
