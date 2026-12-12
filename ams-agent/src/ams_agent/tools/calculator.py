"""The calculator: the sums and day counts an answer needs, done in code.

In:  calculate(expressions): sums like "420 / 2" and day counts like
     "days(2026-11-16, 2027-01-02)", written with the records' numbers.
Out: one line each: "420 / 2 = 210", or why it wasn't worked out; the
     lines worked out ride along as the artifact, for the number check.

How: each expression is read (ast), never run: numbers, + - * / ( ),
% and days() only, in Decimal, rounded to 2 places. Every number in it
must already be in a tool result, the question, the asker's details or
today's date (review.py's number_sources), so it can't launder one.

Watch out: 0-12 and 100 pass as they are (halves, months, per cent),
so "1000 * 2" is allowed; days() counts calendar days, not working days.
"""

import ast
import operator
import re
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from langchain.tools import ToolRuntime, tool

from ams_agent.context import Context, about_asker
from ams_agent.middleware.review import number_sources
from ams_agent.number_check import DASHES, not_found

# Numbers a sum may use without a record: halves, months, per cent.
CONSTANTS = " ".join(str(n) for n in [*range(13), 100])
DAYS = re.compile(r"days\(\s*(\d{4}-\d{2}-\d{2})\s*,"
                  r"\s*(\d{4}-\d{2}-\d{2})\s*\)")
DIGIT_COMMA = re.compile(r"(?<=\d),(?=\d)")  # "1,68,600" -> "168600"
PER_CENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")  # "10%" -> "(10 / 100)"
SIGNS = str.maketrans({"×": "*", "÷": "/"})  # x and ÷
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub,
             ast.Mult: operator.mul, ast.Div: operator.truediv}
LONGEST = 300  # characters in one expression
CENTS = Decimal("0.01")


def _days(match: re.Match) -> str:
    """days(from, to): calendar days from the first date to the second."""
    first, second = (date.fromisoformat(d) for d in match.groups())
    return str((second - first).days)


def _value(node: ast.AST) -> Decimal:
    """An expression's value; ValueError for anything but plain sums."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Decimal(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_value(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](_value(node.left),
                                        _value(node.right))
    raise ValueError("only numbers, + - * / ( ), % and days() can be"
                     " used")


def work_out(expression: str) -> str:
    """The value of one expression, as written in the reply: "210"."""
    if len(expression) > LONGEST:
        raise ValueError(f"longer than {LONGEST} characters")
    text = DAYS.sub(_days, expression.translate(DASHES).translate(SIGNS))
    text = PER_CENT.sub(r"(\1 / 100)", DIGIT_COMMA.sub("", text))
    tree = ast.parse(text.strip(), mode="eval")
    value = _value(tree.body).quantize(CENTS, ROUND_HALF_UP)
    return format(value.normalize() + 0, "f")  # + 0: no "-0"


def line(expression: str, sources: list[str]) -> tuple[str, bool]:
    """One reply line, and whether it was worked out."""
    unknown = not_found(expression, [*sources, CONSTANTS])
    if unknown:
        return (f"{expression}: not worked out: in no tool result:"
                f" {', '.join(unknown)}. Use the numbers the tools gave.",
                False)
    try:
        return f"{expression} = {work_out(expression)}", True
    except (SyntaxError, ValueError) as e:
        return f"{expression}: not worked out: {e}", False
    except ArithmeticError:  # a division by 0, or too big
        return f"{expression}: can't be worked out", False


@tool(parse_docstring=True, response_format="content_and_artifact")
def calculate(runtime: ToolRuntime[Context],
              expressions: list[str]) -> tuple[str, list[str]]:
    """Work out sums and day counts. Use it for every number your answer
    works out (a total, a difference, a per-night or per-day amount, an
    average, a year, a number of days); never do arithmetic yourself.
    Use only numbers the tools gave or the person wrote.

    Args:
        expressions: One or more, each with numbers, + - * /, brackets
            and %, e.g. "420 / 2", "(1200 + 850) - 1500" or "1686000 *
            10%"; for the days from one date to another,
            "days(2026-11-16, 2027-01-02)".
    """
    sources = number_sources(runtime.state["messages"],
                             about_asker(runtime.context))
    lines = [line(e, sources) for e in expressions]
    return ("\n".join(text for text, _ in lines),
            [text for text, worked in lines if worked])
