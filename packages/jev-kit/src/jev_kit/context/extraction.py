"""Fact extraction from free text.

Template-based on purpose. The alternative - a model that reads text and emits
facts - makes the fact store unverifiable: a fact whose provenance is "a model said
so" cannot be audited, corrected or rolled back. Every extractor here is a named
pattern so that a stored fact can always be traced to the rule that produced it.

Extraction quality is deliberately conservative: it would rather miss a fact than
invent one, because an invented fact silently overrides a real one downstream.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from ..calculations.quantity import Money

MONEY = re.compile(
    r"(?P<prefix>A\$|US\$|\$|AUD|USD|EUR|GBP)\s?(?P<amount>\d[\d,]*(?:\.\d+)?)"
    r"|(?P<amount2>\d[\d,]*(?:\.\d+)?)\s?(?P<currency2>AUD|USD|EUR|GBP)\b",
    re.IGNORECASE,
)
PERCENTAGE = re.compile(r"(?P<value>\d+(?:\.\d+)?)\s?%")
DATE_ISO = re.compile(r"\b(?P<value>\d{4}-\d{2}-\d{2})\b")
DATE_WRITTEN = re.compile(
    r"\b(?P<day>\d{1,2})\s+(?P<month>January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\s+(?P<year>\d{4})\b",
    re.IGNORECASE,
)
DURATION = re.compile(r"\b(?P<value>\d+)\s+(?P<unit>days?|weeks?|months?|years?)\b", re.IGNORECASE)
CODE = re.compile(r"\b(?P<value>[A-Z][A-Z0-9]{1,}(?:_[A-Z0-9]+)+)\b")
BOOLEAN_STATE = re.compile(
    r"\bpolicy\s+(?P<state>expired|active|cancelled)\b", re.IGNORECASE
)

# A subject is the noun phrase immediately before the matched value. These keywords
# map a textual subject to the canonical name used by calculations and policies.
SUBJECT_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("claim amount", "claim_amount"),
    ("claim", "claim_amount"),
    ("deductible", "deductible"),
    ("excess", "deductible"),
    ("approval limit", "approval_limit"),
    ("policy limit", "approval_limit"),
    ("limit", "approval_limit"),
    ("threshold", "threshold"),
    ("coverage", "coverage_amount"),
    ("premium", "premium"),
)

DATE_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("effective from", "effective_from"),
    ("effective", "effective_date"),
    ("expires on", "expiry_date"),
    ("expired on", "expiry_date"),
    ("expiry", "expiry_date"),
    ("incident", "incident_date"),
    ("reported", "reported_date"),
    ("lodged", "lodged_date"),
)

RATE_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("gst", "gst_rate"),
    ("interest", "interest_rate"),
    ("discount", "discount_rate"),
    ("rate", "rate"),
)

CURRENCY_SYMBOLS = {"A$": "AUD", "US$": "USD", "$": "AUD", "AUD": "AUD", "USD": "USD", "EUR": "EUR", "GBP": "GBP"}
MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}


@dataclass(frozen=True, slots=True)
class ExtractedFact:
    subject: str
    kind: str
    value: Any
    pattern: str
    span: tuple[int, int]
    evidence: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "kind": self.kind,
            "value": self.value.to_dict() if isinstance(self.value, Money) else self.value,
            "pattern": self.pattern,
            "span": list(self.span),
            "evidence": self.evidence,
        }


def extract_facts(text: str) -> list[ExtractedFact]:
    """Extract typed facts from a chunk of text, in document order."""

    facts: list[ExtractedFact] = []
    facts.extend(_extract_money(text))
    facts.extend(_extract_percentages(text))
    facts.extend(_extract_dates(text))
    facts.extend(_extract_durations(text))
    facts.extend(_extract_codes(text))
    facts.extend(_extract_boolean_states(text))
    facts.sort(key=lambda fact: fact.span)
    return facts


def _subject_for(
    text: str, span_start: int, fallback: str, keywords: tuple[tuple[str, str], ...] = SUBJECT_KEYWORDS
) -> str:
    """Pick the subject from the *nearest* preceding keyword phrase.

    Taking the first keyword found anywhere in the preceding text is how a
    sentence about a deductible gets labelled as a claim amount: earlier sentences
    win the search. The nearest match is the only one that describes this value.
    """

    window_start = max(0, span_start - 60)
    window = text[window_start:span_start].lower()
    best: tuple[int, int, str] | None = None
    for keyword, subject in keywords:
        position = window.rfind(keyword)
        if position < 0:
            continue
        # rightmost keyword wins; at equal positions the longer phrase is more specific
        candidate = (position, len(keyword), subject)
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    return best[2] if best is not None else fallback


def _extract_money(text: str) -> list[ExtractedFact]:
    facts: list[ExtractedFact] = []
    for match in MONEY.finditer(text):
        if match.group("amount"):
            prefix = match.group("prefix").upper()
            currency = CURRENCY_SYMBOLS.get(prefix, "AUD")
            raw = match.group("amount")
        else:
            currency = CURRENCY_SYMBOLS.get(match.group("currency2").upper(), "AUD")
            raw = match.group("amount2")
        amount = _decimal(raw)
        if amount is None:
            continue
        facts.append(
            ExtractedFact(
                subject=_subject_for(text, match.start(), "amount"),
                kind="money",
                value=Money(amount, currency),
                pattern="money",
                span=(match.start(), match.end()),
                evidence=match.group(0),
            )
        )
    return facts


def _extract_percentages(text: str) -> list[ExtractedFact]:
    facts: list[ExtractedFact] = []
    for match in PERCENTAGE.finditer(text):
        amount = _decimal(match.group("value"))
        if amount is None:
            continue
        facts.append(
            ExtractedFact(
                subject=_subject_for(text, match.start(), "percentage", RATE_KEYWORDS),
                kind="percentage",
                value=float(amount / Decimal(100)),
                pattern="percentage",
                span=(match.start(), match.end()),
                evidence=match.group(0),
            )
        )
    return facts


def _extract_dates(text: str) -> list[ExtractedFact]:
    facts: list[ExtractedFact] = []
    for match in DATE_ISO.finditer(text):
        facts.append(
            ExtractedFact(
                subject=_subject_for(text, match.start(), "date", DATE_KEYWORDS),
                kind="date",
                value=match.group("value"),
                pattern="date_iso",
                span=(match.start(), match.end()),
                evidence=match.group(0),
            )
        )
    for match in DATE_WRITTEN.finditer(text):
        month = MONTHS[match.group("month").lower()]
        value = f"{int(match.group('year')):04d}-{month:02d}-{int(match.group('day')):02d}"
        facts.append(
            ExtractedFact(
                subject=_subject_for(text, match.start(), "date", DATE_KEYWORDS),
                kind="date",
                value=value,
                pattern="date_written",
                span=(match.start(), match.end()),
                evidence=match.group(0),
            )
        )
    return facts


def _extract_durations(text: str) -> list[ExtractedFact]:
    return [
        ExtractedFact(
            subject=_subject_for(text, match.start(), "duration"),
            kind="duration",
            value=f"{int(match.group('value'))} {match.group('unit').lower().rstrip('s')}",
            pattern="duration",
            span=(match.start(), match.end()),
            evidence=match.group(0),
        )
        for match in DURATION.finditer(text)
    ]


def _extract_codes(text: str) -> list[ExtractedFact]:
    return [
        ExtractedFact(
            subject=_subject_for(text, match.start(), "code"),
            kind="identifier",
            value=match.group("value"),
            pattern="code",
            span=(match.start(), match.end()),
            evidence=match.group(0),
        )
        for match in CODE.finditer(text)
    ]


def _extract_boolean_states(text: str) -> list[ExtractedFact]:
    facts: list[ExtractedFact] = []
    for match in BOOLEAN_STATE.finditer(text):
        state = match.group("state").lower()
        facts.append(
            ExtractedFact(
                subject="policy_state",
                kind="state",
                value=state,
                pattern="policy_state",
                span=(match.start(), match.end()),
                evidence=match.group(0),
            )
        )
        if state == "expired":
            facts.append(
                ExtractedFact(
                    subject="policy_expired",
                    kind="boolean",
                    value=True,
                    pattern="policy_state",
                    span=(match.start(), match.end()),
                    evidence=match.group(0),
                )
            )
    return facts


def _decimal(raw: str) -> Decimal | None:
    try:
        return Decimal(raw.replace(",", ""))
    except (InvalidOperation, AttributeError):  # pragma: no cover - defensive
        return None


__all__ = ["DATE_KEYWORDS", "ExtractedFact", "RATE_KEYWORDS", "SUBJECT_KEYWORDS", "extract_facts"]
