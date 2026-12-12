"""The department tools: right numbers, HR only, small.

No model is called: the tools are run directly on a copy of the HR
database, and each number is checked against a separate count.
"""

import json
import sqlite3
from types import SimpleNamespace

import pytest

from ams_agent.context import context_for
from ams_agent.permissions import may_use
from ams_agent.tools.departments import (
    DEPARTMENTS,
    claims_review,
    get_department_claims,
    get_department_leave,
    leave_review,
)
from ams_agent.tools.records import TOOLS

ANANYA = "AMS-1015"  # Engineering, not HR
HR = "AMS-1005"  # People Operations' head
MAX_CHARS = 8000  # 7.1's example contract: 8,000 characters of output


def run(tool, who: str, department: str) -> dict:
    """Call a tool as this person, the way the agent would."""
    runtime = SimpleNamespace(context=context_for(who))
    return json.loads(tool.func(runtime, department))


def hand_count(db, department: str) -> tuple[int, float]:
    """People losing days and days lost, counted in SQL alone."""
    with sqlite3.connect(db) as con:
        return con.execute(
            "SELECT COUNT(*), SUM(unused - keep) FROM ("
            " SELECT b.entitled_days + b.carried_over_days - b.used_days"
            "  - b.pending_days AS unused,"
            "  CASE b.leave_type WHEN 'annual' THEN 5 ELSE 10 END AS keep"
            " FROM employees e JOIN leave_balances b USING (employee_id)"
            " WHERE e.department = ? AND b.leave_year = 2026"
            " AND b.leave_type IN ('annual', 'pto')"
            " AND NOT (e.status = 'notice_period'"
            "  AND e.last_working_day <= '2026-12-31'))"
            " WHERE unused > keep", (department,)).fetchone()


# ── Leave ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("department", ["Sales", "Finance"])
def test_leave_totals_match_a_hand_count(hr_db, department):
    people, days = hand_count(hr_db, department)
    totals = leave_review(department)["totals"]
    assert totals["people_losing_days"] == people
    assert totals["days_lost"] == days


def test_people_leaving_are_settled_not_lost(hr_db):
    review = leave_review("Engineering")
    settled = {r["employee_id"] for r in review["settled_on_leaving"]["rows"]}
    losing = {r["employee_id"] for r in review["most_days_lost"]["rows"]}
    assert review["totals"]["people_settled_on_leaving"] == 9
    assert settled and not settled & losing


def test_the_top_list_is_capped_and_says_how_many_more(hr_db):
    review = leave_review("Engineering")
    top = review["most_days_lost"]
    assert len(top["rows"]) == 10
    assert top["more"] == review["totals"]["people_losing_days"] - 10
    lost = [r["lost"] for r in top["rows"]]
    assert lost == sorted(lost, reverse=True)


def test_the_head_is_named(hr_db):
    assert leave_review("Sales")["head"] == "AMS-1003"


# ── Claims ──────────────────────────────────────────────────────────

def rules(department: str) -> set[tuple[str, str]]:
    rows = claims_review(department)["breaking_rules"]["rows"]
    return {(r["claim_id"], r["rule"]) for r in rows}


def test_each_broken_rule_is_found_with_its_section(hr_db):
    assert rules("Sales") == {("EXP-0001", "hotel_over_limit"),
                              ("EXP-0001", "late_needs_head_approval"),
                              ("EXP-0002", "late_needs_head_approval")}
    assert rules("Delivery") == {("EXP-0006", "hotel_over_limit")}
    assert rules("Engineering") == {("EXP-0003", "too_old_to_pay")}
    assert rules("Finance") == set()
    hotel = claims_review("Delivery")["breaking_rules"]["rows"][0]
    assert hotel["section"] == "Finance 3.5.1"
    assert "5500 INR a night" in hotel["detail"]


def test_unpaid_claims_are_counted(hr_db):
    with sqlite3.connect(hr_db) as con:
        expected = con.execute(
            "SELECT COUNT(*) FROM expense_claims JOIN employees"
            " USING (employee_id) WHERE department = 'Sales'"
            " AND expense_claims.status IN ('submitted', 'approved')"
        ).fetchone()[0]
    assert claims_review("Sales")["unpaid"]["count"] == expected == 9


# ── HR only, valid input, small output ─────────────────────────────

@pytest.mark.parametrize("tool", [get_department_leave,
                                  get_department_claims])
def test_only_hr_is_offered_and_allowed(hr_db, tool):
    assert tool in TOOLS  # the agent's one shared list
    assert not may_use(context_for(ANANYA), tool.name)
    assert may_use(context_for(HR), tool.name)
    assert "error" in run(tool, ANANYA, "Sales")
    assert "error" not in run(tool, HR, "Sales")


def test_an_unknown_department_names_the_valid_ones(hr_db):
    reply = run(get_department_leave, HR, "Engg")
    assert "Engineering" in reply["error"]


@pytest.mark.parametrize("department", [*DEPARTMENTS, "All"])
def test_every_answer_stays_small(hr_db, department):
    for tool in (get_department_leave, get_department_claims):
        assert len(json.dumps(run(tool, HR, department))) < MAX_CHARS


def test_all_is_the_whole_company_from_code(hr_db):
    every = leave_review("All")["totals"]
    for key, total in every.items():
        assert total == sum(leave_review(d)["totals"][key]
                            for d in DEPARTMENTS)
    claims = claims_review("All")
    assert claims["claims"] == sum(claims_review(d)["claims"]
                                   for d in DEPARTMENTS)
    assert claims["breaking_rules"]["claims"] == sum(
        claims_review(d)["breaking_rules"]["claims"] for d in DEPARTMENTS)
    lines = leave_review("All")["by_department"]
    assert lines["Sales"]["days_lost"] == leave_review("Sales")["totals"][
        "days_lost"]
    assert claims["by_department"]["Sales"]["breaking_rules"] == \
        claims_review("Sales")["breaking_rules"]["claims"]
