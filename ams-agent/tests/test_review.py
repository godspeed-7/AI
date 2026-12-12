"""The reviewer: every number checked in code first (HR: 2 rounds);
its working kept out of its problem lists; a helper's reply is a claim,
its lookups are evidence.

Scripted models, no API calls.
"""

from conftest import ANANYA, Chat, Verdict, answer, calls
from langchain_core.messages import ToolMessage

import ams_agent.middleware.review as review_mod
from ams_agent.middleware.review import (
    is_review_note,
    lookups,
    number_sources,
)
from ams_agent.number_check import not_found, numbers

HR = "AMS-1005"  # People Operations' head
SALES = calls(("get_department_leave", {"department": "Sales"}))


def notes(chat) -> list[str]:
    return [m.text for m in chat.new if is_review_note(m)]


def test_numbers_are_read_as_people_write_them():
    found = numbers("1. Sales loses 8,878.5 days (INR 16,86,000; 2,336.50)"
                    " by 2027-03-31, Finance 3.8.3, AMS-1020, L2,"
                    " EXP-1141 to 1143, 14–22 Oct")
    assert set(found) == {"8878.5", "1686000", "2336.5", "2027", "3", "31",
                          "3.8.3", "14", "22"}
    assert not_found("Lost: 463.5 days; total 999.", ['{"lost": 463.5}']) \
        == ["999"]
    # IDs after one prefix are IDs; a number of another width isn't.
    assert set(numbers("staff AMS-1013, 1102, 1977; AMS-1013, 15 days")) \
        == {"15"}
    # A line break escaped inside a tool's JSON text.
    assert not_found("See 3.8.4.", ['"text": "rules\\n3.8.4 Receipts"']) \
        == []


def test_hr_numbers_not_from_a_tool_go_back(models):
    main = models[0]
    hr = Chat(main, who=HR)
    hr.ask("Prepare the year-end leave review for Sales",
           SALES, answer("Sales loses 999 days."),
           answer("Sales loses 463.5 days."))
    assert len(notes(hr)) == 1 and "999" in notes(hr)[0]
    assert hr.new[-1].text == "Sales loses 463.5 days."


def test_still_not_found_after_two_rounds_is_listed(models):
    main = models[0]
    hr = Chat(main, who=HR)
    hr.ask("Prepare the year-end leave review for Sales", SALES,
           *[answer("Sales loses 999 days.") for _ in range(3)])
    assert len(notes(hr)) == 2  # HR: 2 rounds
    final = hr.new[-1].text
    assert final.startswith("Sales loses 999 days.")
    assert final.endswith("Not found in the records, so check before"
                          " using: 999.")


def test_everyones_numbers_are_checked_one_round(chat):
    chat.ask("How many annual days do I have?",
             calls(("get_leave_balance", {})),
             *[answer("You have 999 days.") for _ in range(2)])
    assert len(notes(chat)) == 1 and "calculate" in notes(chat)[0]
    assert chat.new[-1].text.endswith("check before using: 999.")


def rejecting(monkeypatch, **verdict):
    """A reviewer that always gives this verdict."""
    monkeypatch.setattr(review_mod, "chat_model", lambda *a, **k: Verdict(
        lambda schema: schema(**verdict)))


def test_hr_gets_two_review_rounds_others_one(models, monkeypatch):
    rejecting(monkeypatch, approved=False, missing=["the leave balance"])
    main = models[0]
    hr, ananya = Chat(main, who=HR), Chat(main, who=ANANYA)
    hr.ask("Prepare the year-end review", *[answer() for _ in range(3)])
    ananya.ask("How many annual days do I have?",
               *[answer() for _ in range(2)])
    assert len(notes(hr)) == 2
    assert len(notes(ananya)) == 1


def test_the_reviewers_working_alone_doesnt_send_back(models, monkeypatch):
    rejecting(monkeypatch, approved=False, notes="Totals add up: ok.")
    chat = Chat(models[0])
    chat.ask("How many annual days do I have?", answer())
    assert not notes(chat)


def test_a_helpers_reply_is_a_claim_its_lookups_are_evidence():
    reply = ToolMessage("Sales loses 999 days.", tool_call_id="1",
                        name="helper",
                        artifact=['get_department_leave: {"lost": 463.5}'])
    shown = lookups([reply])
    assert shown[0].startswith("helper (another agent's reply: a claim")
    assert shown[1] == 'helper looked up get_department_leave: {"lost": 463.5}'
    sources = number_sources([reply], about="")
    assert not_found("Sales loses 463.5 days.", sources) == []
    assert not_found("Sales loses 999 days.", sources) == ["999"]
