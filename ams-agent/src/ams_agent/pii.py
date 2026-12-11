"""Personal data: found, swapped for placeholders, put back for the screen.

In:  hide(text, vault) before any model; restore(text, vault) for the
     screen; mask_trace(data=...), Langfuse's mask hook.
Out: "my number is [PHONE_1]" and the vault {"[PHONE_1]": "98450 12345"}.

How: Presidio's pattern recognisers, only for PII_KINDS, plus two of
ours (emails at any domain, UANs); the surest find wins an overlap.

Watch out: a format nobody wrote a pattern for gets through. Names and
employee IDs stay on purpose (config.PII_KINDS).
"""

import re
from collections.abc import Callable
from functools import cache, lru_cache

from pydantic import BaseModel

from ams_agent.config import (
    PII_KINDS,
    PII_MIN_SCORE,
    PII_PHONE_REGIONS,
    PII_SPACY_MODEL,
)

VAULT_KEY = "pii_vault"  # the chat's placeholders, in the agent's state
# Every kind has 4 digits in a row or an @: other text skips Presidio.
MAYBE = re.compile(r"\d{4}|@")
EMAIL = r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"


@cache
def analyzer():
    """Presidio, with only the recognisers PII_KINDS needs. Loads in a
    few seconds: the app does it at start."""
    # Imported here: restore() alone (the app's history) needs none of it.
    from presidio_analyzer import (
        AnalyzerEngine,
        Pattern,
        PatternRecognizer,
        RecognizerRegistry,
    )
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    from presidio_analyzer.predefined_recognizers import (
        CreditCardRecognizer,
        InAadhaarRecognizer,
        InPanRecognizer,
        PhoneRecognizer,
        UsBankRecognizer,
        UsSsnRecognizer,
    )

    registry = RecognizerRegistry(recognizers=[
        PhoneRecognizer(supported_regions=PII_PHONE_REGIONS),
        CreditCardRecognizer(),
        UsSsnRecognizer(),
        UsBankRecognizer(),
        InPanRecognizer(),
        InAadhaarRecognizer(),
        # Presidio's own checks the domain against the public list, so
        # internal ones (.corp, our data's .example) would get through.
        PatternRecognizer(supported_entity="EMAIL_ADDRESS",
                          patterns=[Pattern("email", EMAIL, 0.9)]),
        # 12 digits from 100 or 101: only counted near these words.
        PatternRecognizer(supported_entity="IN_UAN",
                          patterns=[Pattern("uan", r"\b10[01]\d{9}\b", 0.1)],
                          context=["uan", "pf", "provident", "epf"]),
    ], supported_languages=["en"])
    nlp = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": PII_SPACY_MODEL}],
    }).create_engine()
    return AnalyzerEngine(registry=registry, nlp_engine=nlp,
                          supported_languages=["en"])


def findings(text: str) -> list:
    """The personal values in the text, in order, none overlapping."""
    if not MAYBE.search(text):
        return []
    found = analyzer().analyze(text, language="en", entities=list(PII_KINDS),
                               score_threshold=PII_MIN_SCORE)
    kept = []  # surest first, then longest: "+91 98450 12345", not "98450"
    for f in sorted(found, key=lambda f: (-f.score, f.start - f.end)):
        if all(f.end <= k.start or f.start >= k.end for k in kept):
            kept.append(f)
    return sorted(kept, key=lambda f: f.start)


def swap(text: str, found: list, placeholder: Callable[[str, str], str]
         ) -> str:
    """The text with each find replaced by placeholder(kind, value)."""
    parts, at = [], 0
    for f in found:
        parts += [text[at:f.start],
                  placeholder(PII_KINDS[f.entity_type], text[f.start:f.end])]
        at = f.end
    return "".join(parts) + text[at:]


def hide(text: str, vault: dict[str, str]) -> tuple[str, dict[str, str]]:
    """The text with placeholders, and the vault with any new ones. A
    value seen before in the chat keeps its placeholder."""
    found = findings(text)
    if not found:
        return text, vault
    vault = dict(vault)
    known = {value: p for p, value in vault.items()}

    def placeholder(kind: str, value: str) -> str:
        if value not in known:
            n = sum(p.startswith(f"[{kind}_") for p in vault) + 1
            known[value] = f"[{kind}_{n}]"
            vault[known[value]] = value
        return known[value]

    return swap(text, found, placeholder), vault


def restore(text: str, vault: dict[str, str]) -> str:
    """The real values back in, for the person's screen only."""
    for placeholder, value in vault.items():
        text = text.replace(placeholder, value)
    return text


@lru_cache(maxsize=4096)  # a trace repeats the same text in many steps
def masked(text: str) -> str:
    """For traces: each value as its kind alone ("[PHONE]")."""
    found = findings(text)
    return swap(text, found, lambda kind, _: f"[{kind}]") if found else text


def mask_trace(*, data, **_):
    """Langfuse's mask hook: runs on each step's input and output before
    it is sent. Placeholders pass as they are; the vault is hidden."""
    if isinstance(data, str):
        return masked(data)
    if isinstance(data, dict):
        return {k: "[hidden]" if k == VAULT_KEY else mask_trace(data=v)
                for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [mask_trace(data=v) for v in data]
    if isinstance(data, BaseModel):  # messages
        return mask_trace(data=data.model_dump())
    return data
