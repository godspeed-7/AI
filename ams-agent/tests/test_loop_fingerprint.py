"""Failure scenario 1: the same call again and again. The loop
fingerprint skips a repeat and stops the question at the second one;
reworded searches are capped instead."""

import json
import sqlite3
import threading

from conftest import HANDBOOK, answer, calls

import ams_agent.tools.policy_search as search_mod
import ams_agent.tools.records as records_mod
from ams_agent.config import MAX_SEARCHES
from ams_agent.middleware.budget import STOP_REPLY, stopped_by
from ams_agent.middleware.loop_fingerprint import TWIN, fingerprint, is_repeat

BALANCE = ("get_leave_balance", {})


def test_fingerprint_ignores_case_punctuation_and_word_order():
    def search(query, name="search_policies"):
        return {"name": name, "args": {"query": query}}

    a = search("Leave carry-over, India")
    b = search("india carry over LEAVE")
    c = search("carry over leave US")
    d = search("Leave carry-over, India", name="get_pay")
    assert fingerprint(a) == fingerprint(b)
    assert fingerprint(a) != fingerprint(c)  # other words
    assert fingerprint(a) != fingerprint(d)  # another tool


def test_repeat_is_not_run_and_gets_the_earlier_result(chat):
    chat.ask("How much leave do I have?",
             calls(BALANCE), calls(BALANCE), answer("You have 7 days."))
    first, second = chat.tool_results()
    assert not is_repeat(first)
    assert is_repeat(second)  # written by the fingerprint, tool not run
    assert first.text in second.text  # the model still gets the data
    assert chat.new[-1].text == "You have 7 days."


def test_second_repeat_stops_the_question_early(chat):
    chat.ask("How much leave do I have?",
             calls(BALANCE), calls(BALANCE), calls(BALANCE), answer("never"))
    assert stopped_by(chat.new[-1]) == "repeated_calls"
    assert chat.new[-1].text == STOP_REPLY
    assert len(chat.main.seen) == 3  # stopped at call 3, not at the limit


def test_same_call_twice_in_one_reply(chat):
    chat.ask("How much leave do I have?",
             calls(BALANCE, BALANCE), answer())
    results = chat.tool_results()
    assert [is_repeat(m) for m in results] == [False, True]
    assert results[1].text == TWIN


def test_reworded_search_is_caught_after_clean_up(chat):
    chat.ask("Can I carry over leave?",
             calls(("search_policies", {"query": "Leave carry-over, India"})),
             calls(("search_policies", {"query": "india carry over leave"})),
             answer())
    assert [is_repeat(m) for m in chat.tool_results()] == [False, True]


def test_search_cap_stops_really_different_searches(chat):
    queries = ["carry over", "unused leave", "leave next year", "lapse"]
    chat.ask("Can I carry over leave?",
             *[calls(("search_policies", {"query": q})) for q in queries],
             answer())
    results = chat.tool_results()
    assert [m.status for m in results] == ["success"] * MAX_SEARCHES + [
        "error"]  # the fourth is refused, not run
    assert all(HANDBOOK in m.text for m in results[:MAX_SEARCHES])


def test_a_write_clears_the_list(chat):
    booking = ("submit_leave_request", {"leave_type": "annual",
                                        "start_date": "2026-12-21",
                                        "end_date": "2026-12-22"})
    chat.ask("Book 21-22 Dec, then show my balance",
             calls(BALANCE), calls(booking))
    chat.confirm(True, calls(BALANCE), answer())
    after = chat.tool_results()
    assert not any(is_repeat(m) for m in after)  # the balance ran again
    annual = json.loads(after[-1].text)["records"][0]
    assert annual["pending"] == 2  # today's data, not the earlier read


def test_next_question_starts_fresh(chat):
    chat.ask("How much leave do I have?", calls(BALANCE), answer())
    chat.ask("And now?", calls(BALANCE), answer())
    assert not any(is_repeat(m) for m in chat.tool_results())


def test_database_down_then_up_is_not_remembered(chat, monkeypatch):
    real, failures = records_mod.connect, iter(range(2))

    def flaky(*args, **kwargs):  # down for the first try and its retry
        if next(failures, None) is not None:
            raise sqlite3.OperationalError("unable to open database file")
        return real(*args, **kwargs)

    monkeypatch.setattr(records_mod, "connect", flaky)
    chat.ask("How much leave do I have?",
             calls(BALANCE), calls(BALANCE), answer())
    down, up = chat.tool_results()
    assert down.status == "error" and "unavailable" in down.text
    assert not is_repeat(up) and "annual" in up.text  # ran, got the data


def test_search_time_out_is_not_remembered(chat, monkeypatch):
    slow = threading.Event()
    first = iter([True])

    def retrieve(queries, pipeline):
        if next(first, False):
            slow.wait(1)  # longer than the time-out below
        return [[]]

    monkeypatch.setattr(search_mod, "retrieve", retrieve)
    monkeypatch.setattr(search_mod, "SEARCH_TIMEOUT", 0.05)
    query = ("search_policies", {"query": "carry over"})
    chat.ask("Can I carry over leave?", calls(query), calls(query), answer())
    timed_out, again = chat.tool_results()
    slow.set()
    assert timed_out.status == "error" and "took over" in timed_out.text
    assert not is_repeat(again) and again.text == HANDBOOK
