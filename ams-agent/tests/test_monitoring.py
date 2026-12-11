"""What's watched after each answer: the online checks that become
scores in Langfuse, and old app traces deleted after TRACE_KEEP_DAYS."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from conftest import answer, calls

import ams_agent.observability.tracing as tracing_mod
from ams_agent.config import TRACE_ENVIRONMENT, TRACE_KEEP_DAYS
from ams_agent.observability.quality import checks

BALANCE = ("get_leave_balance", {})
BOOKING = ("submit_leave_request", {"leave_type": "annual",
                                    "start_date": "2026-12-21",
                                    "end_date": "2026-12-22"})


# ── The online checks ───────────────────────────────────────────────

def test_a_repeated_call_is_flagged(chat):
    chat.ask("How much leave do I have?",
             calls(BALANCE), calls(BALANCE), answer("You have 7 days."))
    assert "repeated_call:get_leave_balance" in checks(chat.new)


def test_a_cancel_at_confirm_is_flagged(chat):
    chat.ask("Book 21-22 Dec", calls(BOOKING))
    chat.confirm(False, answer("Not booked."))
    assert "cancelled:submit_leave_request" in checks(chat.new)


def test_a_plain_answer_flags_nothing(chat):
    chat.ask("How much leave do I have?",
             calls(BALANCE), answer("You have 7 days."))
    assert checks(chat.new) == []


def test_a_confirmed_booking_is_not_flagged_as_cancelled(chat):
    chat.ask("Book 21-22 Dec", calls(BOOKING))
    chat.confirm(True, answer("Booked."))
    assert checks(chat.new) == []


# ── Trace retention ─────────────────────────────────────────────────

class FakeLangfuse:
    """Langfuse's API, with traces as (trace ID, environment, start)."""

    def __init__(self, traces, page_size=2):
        self.traces, self.page_size, self.deleted = traces, page_size, []
        self.api = SimpleNamespace(
            observations=SimpleNamespace(get_many=self.get_many),
            trace=SimpleNamespace(delete_multiple=self.delete_multiple))

    def get_many(self, *, environment, to_start_time, cursor, **_):
        found = [SimpleNamespace(trace_id=t) for t, env, at in self.traces
                 if env == environment and at < to_start_time]
        start = int(cursor or 0)
        end = start + self.page_size
        return SimpleNamespace(
            data=found[start:end],
            meta=SimpleNamespace(cursor=str(end) if end < len(found)
                                 else None))

    def delete_multiple(self, *, trace_ids):
        self.deleted += trace_ids


def ago(days: int) -> datetime:
    return datetime.now(UTC) - timedelta(days=days)


def test_only_old_app_traces_are_deleted(monkeypatch):
    old = TRACE_KEEP_DAYS + 1
    fake = FakeLangfuse([
        ("app-old-1", TRACE_ENVIRONMENT, ago(old)),
        ("app-old-2", TRACE_ENVIRONMENT, ago(old + 10)),
        ("app-old-3", TRACE_ENVIRONMENT, ago(old + 20)),  # a 2nd page
        ("app-new", TRACE_ENVIRONMENT, ago(1)),
        ("eval-old", "sdk-experiment", ago(old)),  # eval runs are kept
    ])
    monkeypatch.setattr(tracing_mod, "client", lambda: fake)
    assert tracing_mod.delete_old_traces() == 3
    assert sorted(fake.deleted) == ["app-old-1", "app-old-2", "app-old-3"]


def test_langfuse_down_deletes_nothing_and_never_fails(monkeypatch):
    monkeypatch.setattr(tracing_mod, "client", lambda: None)
    assert tracing_mod.delete_old_traces() == 0

    def broken(**_):
        raise ConnectionError
    fake = FakeLangfuse([])
    fake.api.observations.get_many = broken
    monkeypatch.setattr(tracing_mod, "client", lambda: fake)
    assert tracing_mod.delete_old_traces() == 0
