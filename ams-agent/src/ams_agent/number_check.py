"""The number check: every number in an answer must come from the records.

In:  the draft answer, and the texts it may take numbers from (tool
     results, the person's messages, their details, today's date).
Out: not_found(): the draft's numbers found in none of them, as written.

How: plain code, no model: pull the numbers out of both sides, drop
their commas and trailing zeros ("2,336.50" = "2336.5"), compare. A
number glued to letters (an ID like AMS-1020, a grade like L2) or a
list marker ("1. ") isn't a number; "3.8.3" is a section, kept whole.

Watch out: a number the model worked out itself is not found, on
purpose: code does the arithmetic (tools/calculator.py). It catches
numbers from nowhere, not a real number used wrongly: a 2000 in the
results (a form's limit) lets a 2000 the model worked out through.
"""

import re
from decimal import Decimal, InvalidOperation

# A number: "8,878.5", "16,86,000" (Indian), "104", "4.4", or a section
# like "3.8.3"; not part of a word (AMS-1020, L2, 2nd): no letter or
# lettered ID right before it, no letter right after it.
NUMBER = re.compile(
    r"(?<![\w.])(?<![A-Za-z]-)"
    r"(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)*)"
    r"(?![\w])")
# A record ID, and the IDs written after it without their prefix:
# AMS-1020, "EXP-1141 to 1143", "AMS-1013, 1102, 1413".
IDS = re.compile(r"[A-Za-z]+-(\d+)((?:(?:\s*,\s*|\s+(?:to|and)\s+|-)\d+)*)")
MORE = re.compile(r"(\s*,\s*|\s+(?:to|and)\s+|-)(\d+)")


def _without_ids(text: str) -> str:
    """Text without record IDs. A number after an ID counts as an ID
    only with as many digits ("AMS-1013, 15 days": 15 stays)."""
    def drop(match: re.Match) -> str:
        width, rest = len(match[1]), match[2]
        for more in MORE.finditer(rest):
            if len(more[2]) != width:
                return " " + rest[more.start():]
        return " "
    return IDS.sub(drop, text)
LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)  # "1. ", "2) "
# Other hyphens and dashes models write (EXP\u20110642, 14\u201322 Oct).
DASHES = str.maketrans(
    dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2212", "-"))
# Line breaks escaped inside a tool's JSON text ("\\n3.8.4").
ESCAPES = re.compile(r"\\[ntr]")


def _key(token: str) -> str:
    """One way of writing each number: "2,336.50" -> "2336.5"."""
    token = token.replace(",", "")
    if token.count(".") > 1:  # a section, e.g. 3.8.3
        return token
    try:
        return format(Decimal(token).normalize(), "f")
    except InvalidOperation:
        return token


def numbers(text: str) -> dict[str, str]:
    """The numbers in a text: {key: as written}."""
    text = ESCAPES.sub(" ", text.translate(DASHES))
    text = LIST_MARKER.sub(" ", _without_ids(text))
    found = {}
    for match in NUMBER.finditer(text):
        written = match.group(1)
        # A date written 2026-11-16 is three numbers: 2026, 11 and 16.
        for part in written.split("-"):
            found.setdefault(_key(part), part)
    return found


def not_found(draft: str, sources: list[str]) -> list[str]:
    """The draft's numbers that none of the sources has, as written."""
    known = set()
    for text in sources:
        known |= numbers(text).keys()
    return [written for key, written in numbers(draft).items()
            if key not in known]
