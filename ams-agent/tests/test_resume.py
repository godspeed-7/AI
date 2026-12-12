"""Resume after a crash: a run that stopped half-way goes on from its
last saved step, the steps saved aren't run again, and nothing is sent
twice."""

import sqlite3
from contextlib import closing

import pytest
from conftest import ANANYA, Down, answer, calls
from langchain.messages import AIMessage, HumanMessage, ToolMessage

import ams_agent.tools.records as records_mod
import ams_agent.tools.send_review as send_mod
from ams_agent.db import connect
from ams_agent.memory import chat_id, unfinished

HR = "AMS-1005"  # People Operations


class Crash(BaseException):
    """The process dying: nothing in the app catches it."""


def as_app(chat, who: str = ANANYA):
    """The chat under the person's own chat ID, as the app keeps it."""
    chat.config = {"configurable": {"thread_id": chat_id(who)}}
    return chat


def stop_after(chat, question: str, node: str, *replies) -> None:
    """Ask, then stop reading after `node`'s first step, as the app
    does when the page reruns mid-run."""
    chat.main.replies.extend(replies)
    for update in chat.agent.stream(
            {"messages": [HumanMessage(question)]}, context=chat.context,
            config=chat.config, stream_mode="updates", durability="sync"):
        if node in update:
            break


def resume(chat) -> list:
    """What the app does: go on with no new input."""
    return chat.agent.invoke(None, context=chat.context,
                             config=chat.config)["messages"]


def counting(monkeypatch) -> list[str]:
    """The tables the read tools look at, in order."""
    real, seen = records_mod._rows, []

    def rows(sql, *params):
        seen.append(sql.split(" FROM ")[1].split()[0])
        return real(sql, *params)
    monkeypatch.setattr(records_mod, "_rows", rows)
    return seen


def test_a_stopped_run_finishes_without_redoing_steps(chat, monkeypatch):
    seen = counting(monkeypatch)
    as_app(chat)
    stop_after(chat, "My profile, then my balance?", "tools",
               calls(("get_profile", {})),
               calls(("get_leave_balance", {})), answer("Here."))
    assert seen == ["employees"]  # the profile was looked up, then stop
    assert unfinished(chat.agent, ANANYA) == "My profile, then my balance?"

    messages = resume(chat)
    assert messages[-1].text == "Here."
    assert seen == ["employees", "leave_balances"]  # profile not again
    assert unfinished(chat.agent, ANANYA) is None


def test_a_stop_before_the_tools_ran_doesnt_break_the_chat(chat):
    as_app(chat)
    stop_after(chat, "My profile?", "model", calls(("get_profile", {})),
               answer("Here."))
    resume(chat)
    chat.ask("Thanks!", answer("You're welcome."))
    # Every tool call has its result before the next question: Claude
    # refuses a chat with an unanswered one.
    messages = chat.state()["messages"]
    for i, m in enumerate(messages):
        if isinstance(m, AIMessage) and m.tool_calls:
            results = {r.tool_call_id for r in messages[i + 1:]
                       if isinstance(r, ToolMessage)}
            assert {c["id"] for c in m.tool_calls} <= results


def outbox() -> int:
    with closing(connect()) as con:
        return con.execute("SELECT COUNT(*) FROM outbox").fetchone()[0]


def test_a_crash_right_after_sending_sends_nothing_twice(models,
                                                         monkeypatch):
    from conftest import Chat
    chat = as_app(Chat(models[0], who=HR), HR)
    chat.ask("Send every head their review.",
             calls(("send_department_review", {"departments": ["All"]})))
    assert chat.agent.get_state(chat.config).interrupts  # Confirm shown

    real = connect

    class DiesAfterCommit:
        def __init__(self, con):
            self.con = con

        def commit(self):
            self.con.commit()  # the messages are in the outbox...
            raise Crash()  # ...and the process dies before saying so

        def __getattr__(self, name):
            return getattr(self.con, name)

    def dying(write=False):
        con = real(write)
        return DiesAfterCommit(con) if write else con
    monkeypatch.setattr(send_mod, "connect", dying)
    with pytest.raises(Crash):
        chat.confirm(True, answer("Sent."))
    assert outbox() == 6

    monkeypatch.setattr(send_mod, "connect", real)  # the app restarted
    messages = resume(chat)  # the send runs again from its first line
    assert '"already_sent"' in messages[-2].text  # found, not resent
    assert not chat.agent.get_state(chat.config).interrupts  # no Confirm
    assert outbox() == 6


def test_waiting_for_confirm_is_not_unfinished(chat):
    as_app(chat)
    chat.ask("Book 21-22 Dec off.", calls(("submit_leave_request", {
        "leave_type": "annual", "start_date": "2026-12-21",
        "end_date": "2026-12-22"})))
    assert chat.agent.get_state(chat.config).interrupts
    assert unfinished(chat.agent, ANANYA) is None  # it's pending()


def test_a_failed_run_is_not_finished_again(chat):
    as_app(chat)
    with pytest.raises(Down):
        chat.ask("My profile?", *[Down()] * 5)
    # The person saw the error; asking again starts afresh.
    assert unfinished(chat.agent, ANANYA) is None
