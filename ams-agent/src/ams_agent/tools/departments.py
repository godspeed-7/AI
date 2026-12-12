"""Department tools, for HR: one whole department's leave and claims.

In:  a department's name, or "All" (the whole company); the asker must
     be People Operations (hr).
Out: get_department_leave (days lost on 31 December,
     carried over, settled on leaving, pending requests) and
     get_department_claims (claims breaking the Finance Handbook's number
     rules, unpaid claims). Totals plus capped lists, every row with an ID.

How: one fixed SQL query per call; code does every sum and rule check,
so the model only reads a small, exact answer, never the raw rows.

Watch out: leave assumes pending requests are approved and nothing more
is booked. Rules that need reading (Finance 4.6.2, minibar) aren't here.
"""

import json
import re
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, timedelta
from typing import Literal

from langchain.tools import ToolRuntime, tool

from ams_agent.config import PAYROLL, TODAY
from ams_agent.context import Context, Role
from ams_agent.db import connect
from ams_agent.permissions import NOT_ALLOWED

Department = Literal["Delivery", "Engineering", "Finance", "IT and Security",
                     "People Operations", "Sales"]
DEPARTMENTS = Department.__args__
ALL = "All"  # the whole company: its totals come from code, not the model
YEAR_END = date(TODAY.year, 12, 31)
TOP = 10  # people losing the most days, by employee ID
MAX_ROWS = 20  # any other list: "at most 20 rows, not a page dump"

# Employee Handbook 4.4 (India) and 5.4 (US): what carries into next year.
CARRY_OVER = {
    "annual": (5, date(TODAY.year + 1, 3, 31), "Employee 4.4"),
    "pto": (10, date(TODAY.year + 1, 6, 30), "Employee 5.4"),
}
SETTLED = "Employee 3.7 (India), 5.4.4 (US)"  # paid out on leaving

# Finance Handbook, Travel and Expense Policy.
TIER_A = {"Bengaluru", "Chennai", "Delhi NCR", "Hyderabad", "Kolkata",
          "Mumbai", "Pune"}  # 3.2.1; every other Indian city is Tier B
HOTEL_INR = {"L1": (4500, 3000), "L2": (4500, 3000),  # 3.5.1: Tier A, B
             "L3": (6500, 4500), "L4": (6500, 4500),
             "L5": (9000, 6000), "L6": (9000, 6000)}
HOTEL_USD = {"L1": 180, "L2": 180, "L3": 180,  # 3.5.2
             "L4": 250, "L5": 250, "L6": 250}
RECEIPT_ABOVE = {"INR": 500, "USD": 25}  # 3.8.4
DECLARATION_UP_TO = {"INR": 2000, "USD": 50}  # 3.8.5, at most twice a
DECLARATIONS_A_YEAR = 2  # financial year (1 April to 31 March)
LATE_AFTER, LOST_AFTER = 30, 90  # 3.8.2, 3.8.3 (days)
DAYS = re.compile(r"(\d+) days?")  # "Daily allowance, 3 days"


def _refused(context: Context, department: str) -> str | None:
    """Why this call can't run, or None: HR only (offered to HR only,
    checked again here), and one of the six departments."""
    if Role.HR not in context.roles:
        return json.dumps({"error": NOT_ALLOWED})
    if department not in (*DEPARTMENTS, ALL):
        return json.dumps({"error": f"Unknown department {department!r}."
                           f" Use one of: {', '.join(DEPARTMENTS)}; or"
                           f" {ALL}."})
    return None


def _rows(sql: str, *params) -> list[dict]:
    with closing(connect()) as con:
        return [dict(r) for r in con.execute(sql, params)]


def _days(value: float) -> int | float:
    """7.0 -> 7, 0.5 -> 0.5."""
    return int(value) if float(value).is_integer() else value


def _capped(rows: list, cap: int = MAX_ROWS) -> dict:
    """At most `cap` rows, and how many more there are."""
    return {"rows": rows[:cap], "more": max(0, len(rows) - cap)}


def leave_review(department: str) -> dict:
    """Each person's annual leave or PTO at 31 December, worked out by
    code: what carries over, what is lost, who is settled on leaving."""
    people = _rows(
        "SELECT e.employee_id, e.office, e.status, e.last_working_day,"
        " e.manager_id IS NULL AS is_head, b.leave_type,"
        " b.entitled_days + b.carried_over_days - b.used_days"
        "  - b.pending_days AS unused,"
        " (SELECT COUNT(*) FROM leave_requests r"
        "  WHERE r.employee_id = e.employee_id AND r.status = 'pending')"
        "  AS pending_requests,"
        " (SELECT MIN(submitted_on) FROM leave_requests r"
        "  WHERE r.employee_id = e.employee_id AND r.status = 'pending')"
        "  AS oldest_pending"
        " FROM employees e JOIN leave_balances b USING (employee_id)"
        " WHERE (? = 'All' OR e.department = ?) AND b.leave_year = ?"
        " AND b.leave_type IN ('annual', 'pto')"
        " ORDER BY e.employee_id",
        department, department, TODAY.year)
    # Carried-over days count as unused: the data has every one of them
    # used before its deadline (ams-data/db/README.md).
    losing, settled, carried, pending, oldest = [], [], 0.0, 0, []
    for p in people:
        limit, use_by, _ = CARRY_OVER[p["leave_type"]]
        pending += p["pending_requests"]
        if p["oldest_pending"]:
            oldest.append(p["oldest_pending"])
        leaving = (p["status"] == "notice_period"
                   and p["last_working_day"] <= YEAR_END.isoformat())
        if leaving:
            settled.append({"employee_id": p["employee_id"],
                            "last_working_day": p["last_working_day"],
                            "unused": _days(p["unused"])})
            continue
        carried += min(p["unused"], limit)
        lost = p["unused"] - limit
        if lost > 0:
            losing.append({"employee_id": p["employee_id"],
                           "payroll": PAYROLL.get(p["office"], "unknown"),
                           "unused": _days(p["unused"]),
                           "carried_over": limit,
                           "use_by": use_by.isoformat(),
                           "lost": _days(lost)})
    losing.sort(key=lambda r: (-r["lost"], r["employee_id"]))
    heads = [p["employee_id"] for p in people if p["is_head"]]
    return {
        "department": department,
        # The whole company has one head per department.
        "head": heads if department == ALL else next(iter(heads), None),
        "people": len(people),
        "as_of": TODAY.isoformat(),
        "assumes": "pending requests are approved and nothing more is"
                   f" booked before {YEAR_END.isoformat()}",
        "rules": {
            "India": "up to 5 annual days carry over, to use by "
                     f"{CARRY_OVER['annual'][1].isoformat()} (Employee 4.4)",
            "US": "up to 10 PTO days carry over, to use by "
                  f"{CARRY_OVER['pto'][1].isoformat()} (Employee 5.4)",
        },
        "totals": {
            "people_losing_days": len(losing),
            "days_lost": _days(sum(r["lost"] for r in losing)),
            "days_carried_over": _days(carried),
            "people_settled_on_leaving": len(settled),
        },
        "most_days_lost": _capped(losing, TOP),
        "settled_on_leaving": {**_capped(settled), "rule": SETTLED},
        "pending_requests": {"count": pending,
                             "oldest_submitted_on": min(oldest, default=None)},
        **({"by_department": {d: _leave_line(d) for d in DEPARTMENTS}}
           if department == ALL else {}),
    }


def _leave_line(department: str) -> dict:
    """One department's leave totals, for the whole company's view."""
    one = leave_review(department)
    return {"head": one["head"], "people": one["people"], **one["totals"],
            "pending_requests": one["pending_requests"]["count"]}


def _trip_ends(claims: list[dict]) -> dict:
    """Each trip's last day: the hotel check-out day, or the last day
    of the daily allowance; otherwise the expense date."""
    ends = {}
    for c in claims:
        day = date.fromisoformat(c["expense_date"])
        if c["category"] == "hotel" and c.get("nights"):
            day += timedelta(days=c["nights"])
        elif c["category"] == "daily_allowance":
            found = DAYS.search(c["description"] or "")
            day += timedelta(days=int(found[1]) - 1 if found else 0)
        key = c["trip_id"] or c["claim_id"]
        ends[key] = max(ends.get(key, day), day)
    return ends


def _financial_year(day: str) -> int:
    """1 April to 31 March: 2026-02-10 is in financial year 2025."""
    d = date.fromisoformat(day)
    return d.year if d.month >= 4 else d.year - 1


def _broken_rules(claims: list[dict]) -> list[dict]:
    """Every number rule a claim breaks: one row per claim and rule."""
    ends = _trip_ends(claims)
    declarations = Counter()
    found = []

    def add(c, rule, section, detail):
        found.append({"claim_id": c["claim_id"],
                      "employee_id": c["employee_id"],
                      "category": c["category"], "amount": c["amount"],
                      "currency": c["currency"], "rule": rule,
                      "section": section, "detail": detail})

    for c in sorted(claims, key=lambda c: (c["submitted_on"], c["claim_id"])):
        money, grade = c["currency"], c["grade"]
        if c["category"] == "hotel" and c.get("nights"):
            per_night = c["amount"] / c["nights"]
            if money == "INR":
                limit = HOTEL_INR[grade][c["city"] not in TIER_A]
                section = "Finance 3.5.1"
            else:
                limit, section = HOTEL_USD[grade], "Finance 3.5.2"
            if per_night > limit:
                add(c, "hotel_over_limit", section,
                    f"{per_night:g} {money} a night; {grade} limit in"
                    f" {c['city']} is {limit:g}")
        receipt = c["receipt_attached"] == "yes"
        declared = c["lost_receipt_declaration"] == "yes"
        if (c["category"] != "daily_allowance"
                and c["amount"] > RECEIPT_ABOVE[money]
                and not receipt and not declared):
            add(c, "missing_receipt", "Finance 3.8.4",
                f"no receipt above {RECEIPT_ABOVE[money]} {money}")
        if declared:
            key = (c["employee_id"], _financial_year(c["expense_date"]))
            declarations[key] += 1
            if c["amount"] > DECLARATION_UP_TO[money]:
                add(c, "declaration_over_limit", "Finance 3.8.5",
                    f"lost-receipt form allowed up to"
                    f" {DECLARATION_UP_TO[money]} {money}")
            if declarations[key] > DECLARATIONS_A_YEAR:
                add(c, "too_many_declarations", "Finance 3.8.5",
                    f"lost-receipt form no. {declarations[key]} this"
                    " financial year; at most 2")
        submitted = date.fromisoformat(c["submitted_on"])
        after_expense = (submitted
                         - date.fromisoformat(c["expense_date"])).days
        after_trip = (submitted - ends[c["trip_id"] or c["claim_id"]]).days
        if after_expense > LOST_AFTER:
            add(c, "too_old_to_pay", "Finance 3.8.3",
                f"submitted {after_expense} days after the expense")
        elif after_trip > LATE_AFTER:
            add(c, "late_needs_head_approval", "Finance 3.8.3",
                f"submitted {after_trip} days after the trip ended")
    return found


def claims_review(department: str) -> dict:
    """This year's claims of one department, checked by code against
    the Finance Handbook's number rules, and the claims not yet paid."""
    claims = _rows(
        "SELECT c.claim_id, c.employee_id, c.trip_id, c.category,"
        " c.description, c.city, c.nights, c.amount, c.currency,"
        " c.expense_date, c.submitted_on, c.receipt_attached,"
        " c.lost_receipt_declaration, c.status, e.grade"
        " FROM expense_claims c JOIN employees e USING (employee_id)"
        " WHERE (? = 'All' OR e.department = ?) AND c.expense_date >= ?"
        " ORDER BY c.claim_id",
        department, department, f"{TODAY.year}-01-01")
    claimed = defaultdict(float)
    for c in claims:
        claimed[c["currency"]] += c["amount"]
    broken = _broken_rules(claims)
    unpaid = [{"claim_id": c["claim_id"], "employee_id": c["employee_id"],
               "amount": c["amount"], "currency": c["currency"],
               "status": c["status"], "submitted_on": c["submitted_on"],
               "days_waiting": (TODAY - date.fromisoformat(
                   c["submitted_on"])).days}
              for c in claims if c["status"] in ("submitted", "approved")]
    unpaid.sort(key=lambda r: (-r["days_waiting"], r["claim_id"]))
    return {
        "department": department,
        "as_of": TODAY.isoformat(),
        "claims": len(claims),
        "claimed": {k: round(v, 2) for k, v in sorted(claimed.items())},
        "breaking_rules": {
            "claims": len({b["claim_id"] for b in broken}),
            "by_rule": dict(sorted(Counter(b["rule"] for b in broken)
                                   .items())),
            **_capped(broken),
        },
        "unpaid": {"count": len(unpaid), **_capped(unpaid)},
        "rules": {
            "hotel": "a night at most the grade's limit (Finance 3.5.1"
                     " India, 3.5.2 US)",
            "receipt": f"needed above {RECEIPT_ABOVE['INR']} INR or"
                       f" {RECEIPT_ABOVE['USD']} USD; not for daily"
                       " allowances (Finance 3.8.4)",
            "lost_receipt_form": f"up to {DECLARATION_UP_TO['INR']} INR"
                                 f" or {DECLARATION_UP_TO['USD']} USD, at"
                                 f" most {DECLARATIONS_A_YEAR} a financial"
                                 " year (Finance 3.8.5)",
            "late": f"submitted over {LATE_AFTER} days after the trip:"
                    " the department head approves (Finance 3.8.3)",
            "too_old": f"submitted over {LOST_AFTER} days after the"
                       " expense: not paid (Finance 3.8.3)",
        },
        "not_checked_here": "rules that need reading a description, like"
                            " no minibar or alcohol (Finance 4.6.2)",
        **({"by_department": {d: _claims_line(d) for d in DEPARTMENTS}}
           if department == ALL else {}),
    }


def _claims_line(department: str) -> dict:
    """One department's claim totals, for the whole company's view."""
    one = claims_review(department)
    return {"claims": one["claims"], "claimed": one["claimed"],
            "breaking_rules": one["breaking_rules"]["claims"],
            "unpaid": one["unpaid"]["count"]}


@tool(parse_docstring=True)
def get_department_leave(runtime: ToolRuntime[Context],
                         department: Department | Literal["All"]) -> str:
    """Year-end leave review of one department, for People Operations.

    Worked out by code for each person's annual leave (India) or PTO
    (US): days unused at 31 December, how many carry over and by when
    to use them, and how many are lost. People leaving before then are
    listed as settled on leaving. Returns the department's head, totals,
    the people losing the most days (by employee ID), and its pending
    leave requests. Quote these numbers; don't add them up yourself:
    "All" gives the whole company's totals and each department's.

    Args:
        department: One of the six departments, e.g. "Sales"; or "All"
            for the whole company in one call (its lists are company-wide;
            ask a department for its own lists).
    """
    refused = _refused(runtime.context, department)
    return refused or json.dumps(leave_review(department))


@tool(parse_docstring=True)
def get_department_claims(runtime: ToolRuntime[Context],
                          department: Department | Literal["All"]) -> str:
    """Year-end expense review of one department, for People Operations.

    Every claim this year checked by code against the Finance Handbook's
    number rules: hotel limit per night, receipts, lost-receipt forms,
    the 30 and 90 day deadlines. Returns totals, the claims that break a
    rule (claim ID, rule, handbook section), and the claims not yet
    paid, and the rules checked. Rules that need reading a description
    are not checked here. Quote these numbers; don't add them up
    yourself: "All" gives the whole company's totals and each
    department's.

    Args:
        department: One of the six departments, e.g. "Sales"; or "All"
            for the whole company in one call (its lists are company-wide;
            ask a department for its own lists).
    """
    refused = _refused(runtime.context, department)
    return refused or json.dumps(claims_review(department))
