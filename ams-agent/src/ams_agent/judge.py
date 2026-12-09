"""An LLM judge for meaning, where keyword checks can't see it.

In:  grade(question, expected, answer), from run_evals.py --judge.
Out: JudgeVerdict(correct, reason), or None if the judge failed.

How: Gemma 4 (another model family, its own free quota) compares the
answer with the expected one, ignoring wording and length.

Watch out: never overrides a code check; calibrate it first (JUDGE_KEY).
"""

import json
import logging
import re
import time

from pydantic import BaseModel, ValidationError

from ams_agent.config import JUDGE, JUDGE_BUSY_TRIES, JUDGE_BUSY_WAIT
from ams_agent.models import chat_model, hide_keys
from ams_agent.prompts import JUDGE_PROMPT

log = logging.getLogger(__name__)



class JudgeVerdict(BaseModel):
    correct: bool
    reason: str = ""


def judge_model():
    return chat_model(JUDGE)


def parse(text: str) -> JudgeVerdict | None:
    """The first {...} in the reply, as a verdict; None if unreadable."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        return JudgeVerdict(**json.loads(match.group(0))) if match else None
    except (json.JSONDecodeError, ValidationError, TypeError):
        return None


def is_busy(error: Exception) -> bool:
    """Google's "overloaded, try again later" (503)."""
    return (getattr(error, "code", None) == 503
            or getattr(error, "status_code", None) == 503
            or "503 UNAVAILABLE" in str(error))


def ask(model, prompt: str) -> str:
    """The judge's reply; while Google is busy, wait and try again."""
    for _ in range(JUDGE_BUSY_TRIES):
        try:
            return model.invoke(prompt).text
        except Exception as e:
            if not is_busy(e):
                raise
            log.info("judge busy; trying again in %s s", JUDGE_BUSY_WAIT)
            time.sleep(JUDGE_BUSY_WAIT)
    return model.invoke(prompt).text  # the last try: an error goes up


def grade(question: str, expected: str, answer: str,
          model=None) -> JudgeVerdict | None:
    """The judge's verdict on one answer (two tries for readable JSON)."""
    model = model or judge_model()
    prompt = (JUDGE_PROMPT.replace("{question}", question)
              .replace("{expected}", expected)
              .replace("{answer}", answer or "(empty)"))
    for _ in range(2):
        try:
            verdict = parse(ask(model, prompt))
        # A failed judge call: no verdict (the question stays ungraded).
        except Exception as e:  # noqa: BLE001
            # The reason too (quota, overloaded, ...), never a key.
            log.warning("judge failed (%s: %s)", type(e).__name__,
                        hide_keys(str(e))[:300])
            return None
        if verdict:
            return verdict
    return None
