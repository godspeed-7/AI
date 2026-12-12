"""The calculator: sums in code, never run as Python, and only with
numbers the records (or the person) gave.

Scripted models, no API calls.
"""

import pytest
from conftest import answer, calls

from ams_agent.middleware.review import is_review_note
from ams_agent.tools.calculator import line, work_out

TRIP = "My Pune hotel was 420 for 2 nights. How much is that a night?"


@pytest.mark.parametrize("expression, value", [
    ("420 / 2", "210"),
    ("1,68,600 / 3", "56200"),  # Indian commas
    ("(1200 + 850) - 1500", "550"),
    ("10 / 3", "3.33"),  # 2 places
    ("0.1 + 0.2", "0.3"),  # Decimal, not float
    ("2025 + 2", "2027"),
    ("days(2026-11-16, 2027-01-02)", "47"),
    ("420 × 2", "840"),
    ("16,86,000 * 10%", "168600"),  # per cent, as the handbook
])
def test_sums_are_worked_out(expression, value):
    assert work_out(expression) == value


@pytest.mark.parametrize("expression", [
    "__import__('os').system('ls')", "2 ** 10", "max(1, 2)", "1 / 0",
    "days(2026-02-30, 2026-03-01)"])
def test_anything_but_a_sum_is_refused(expression):
    text, worked = line(expression, [expression])
    assert not worked and ("not worked out" in text or "can't" in text)


def test_numbers_from_nowhere_are_refused():
    sources = ['{"amount": 420}']
    assert line("420 / 2", sources) == ("420 / 2 = 210", True)
    text, worked = line("2000 + 0", sources)  # laundering 2000
    assert not worked and "2000" in text


def test_a_worked_out_number_passes_the_check(chat):
    chat.ask(TRIP, calls(("calculate", {"expressions": ["420 / 2"]})),
             answer("That is 210 a night."))
    assert chat.tool_results()[0].text == "420 / 2 = 210"
    assert not [m for m in chat.new if is_review_note(m)]


def test_a_refused_sum_is_no_source(chat):
    chat.ask(TRIP, calls(("calculate", {"expressions": ["2000 + 0"]})),
             *[answer("That is 2000 a night.") for _ in range(2)])
    assert [m for m in chat.new if is_review_note(m)]
    assert chat.new[-1].text.endswith("check before using: 2000.")
