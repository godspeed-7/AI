"""The audit log: every tool call's decision and outcome, kept for good.

In:  record(context, call, decision, outcome), from policy.PolicyCheck.
Out: one row in config.AUDIT_DB_PATH: when, which chat, who (ID,
     roles), the tool, its inputs, allow / ask / deny, the outcome.

How: append-only: SQLite triggers refuse any UPDATE or DELETE, and no
tool reads it. The inputs are the model's, so typed values are already
placeholders; masked again (pii.masked) in case.

Watch out: a file on this laptop; production sends it to a write-once
store the app can't change. Not written -> the call fails, not hidden.
"""

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime

from langgraph.config import get_config

from ams_agent import config
from ams_agent.pii import masked

TABLE = """
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT, chat_id TEXT,
    employee_id TEXT, roles TEXT, tool TEXT, inputs TEXT, call_id TEXT,
    decision TEXT, outcome TEXT);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit
BEGIN SELECT RAISE(ABORT, 'the audit log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit
BEGIN SELECT RAISE(ABORT, 'the audit log is append-only'); END;
"""


def connect() -> sqlite3.Connection:
    path = config.AUDIT_DB_PATH  # read each time: tests point it
    path.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(path, timeout=config.SQLITE_WAIT)
    con.row_factory = sqlite3.Row
    con.executescript(TABLE)
    return con


def _chat_id() -> str | None:
    """This run's chat (thread) ID, if there is one."""
    try:
        return get_config().get("configurable", {}).get("thread_id")
    except RuntimeError:  # outside a run
        return None


def record(context, call: dict, decision: str, outcome: str) -> None:
    """One row for one tool call."""
    inputs = masked(json.dumps(call.get("args", {}), sort_keys=True))
    with closing(connect()) as con, con:
        con.execute(
            "INSERT INTO audit (at, chat_id, employee_id, roles, tool,"
            " inputs, call_id, decision, outcome) VALUES"
            " (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now(UTC).isoformat(timespec="seconds"), _chat_id(),
             context.employee_id, ",".join(sorted(context.roles)),
             call["name"], inputs, call.get("id"), decision, outcome))


def rows() -> list[dict]:
    """Every row, oldest first (for people and tests, not the agent)."""
    with closing(connect()) as con:
        return [dict(r) for r in con.execute(
            "SELECT * FROM audit ORDER BY id")]
