"""Preservation levels and the facts a rewritten history must keep."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from contextsage._pipeline.importance import (
    CONSTRAINT,
    CORRECTION,
    DECISION,
    normalize_apostrophes,
)
from contextsage._pipeline.models import HIGH_SEVERITY_RANK, Kind, Preservation, severity_rank
from contextsage._pipeline.signals import mentions_failure
from contextsage.messages import Fact

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from contextsage._pipeline.models import Contradiction, Importance, Unit
    from contextsage.contracts import PreservationPolicy

_STRUCTURAL_REASONS = frozenset(
    {
        "user_correction",
        "active_constraint",
        "decision",
        "failure_details",
        "code_evidence",
        "source_reference",
        "unparsed_content",
        "structured_identifier",
        "user_identifier",
        "identifier_in_failure_context",
    }
)
_REPLACED_VALUE = re.compile(
    r"\binstead\s+of\s++(?P<value>[^.,;!?\n]{1,60}?)(?=\s*+[.,;!?\n]|\s*+$)",
    re.IGNORECASE,
)
"""Possessive whitespace quantifiers keep the pattern linear on long whitespace."""


def classify(
    units: Sequence[Unit],
    importance: Mapping[str, Importance],
    contradictions: Sequence[Contradiction],
    policy: PreservationPolicy,
) -> dict[str, Preservation]:
    """Assign a preservation level to every unit.

    Explicit constraints, corrections, decisions, failure details, important
    identifiers and contradictions are must-preserve regardless of policy.
    Other units follow the policy's thresholds and repetition signal.

    Args:
        units: Units in history order.
        importance: Importance by unit ID.
        contradictions: Detected contradictions.
        policy: The preservation policy.

    Returns:
        The preservation level of each unit, by unit ID.
    """
    thresholds = policy.thresholds
    contradicting = {c.unit_a for c in contradictions} | {c.unit_b for c in contradictions}
    levels: dict[str, Preservation] = {}
    for unit in units:
        score = importance[unit.unit_id]
        if unit.unit_id in contradicting or score.reasons & _STRUCTURAL_REASONS:
            level = Preservation.MUST
        elif "repetitive_low_value" in score.reasons:
            level = Preservation.COMPRESSIBLE
        elif score.value >= thresholds.must or (
            "error_severity" in score.reasons and score.value >= thresholds.error_must
        ):
            level = Preservation.MUST
        elif score.value >= thresholds.should:
            level = Preservation.SHOULD
        else:
            level = Preservation.COMPRESSIBLE
        levels[unit.unit_id] = level
    return levels


def _sentence(text: str, match: re.Match[str]) -> str | None:
    """Return the complete sentence or line containing ``match``.

    Returns:
        The sentence with whitespace collapsed, or ``None`` if it is empty.
    """
    start = max(
        text.rfind("\n", 0, match.start()),
        *(text.rfind(mark, 0, match.start()) for mark in (". ", "! ", "? ")),
    )
    start = 0 if start < 0 else start + 1
    ends = [
        position
        for position in (text.find(mark, match.end()) for mark in ("\n", ". ", "! ", "? "))
        if position >= 0
    ]
    end = min(ends) + 1 if ends else len(text)
    return " ".join(text[start:end].split()) or None


def _failure_evidence(unit: Unit) -> tuple[str, ...]:
    if unit.kind == Kind.ERROR:
        return (unit.text.strip(),) if unit.text.strip() else ()
    return tuple(
        line.strip()
        for line, severity in zip(unit.text.splitlines(), unit.line_severities, strict=True)
        if line.strip()
        and (severity_rank(severity) >= HIGH_SEVERITY_RANK or mentions_failure(line))
    )


def extract_facts(
    units: Sequence[Unit],
    importance: Mapping[str, Importance],
    preservation: Mapping[str, Preservation],
    contradictions: Sequence[Contradiction],
    *,
    carried: Sequence[Fact],
) -> tuple[Fact, ...]:
    """Collect the facts validation will require, in history order.

    Facts come from must-preserve units: identifiers, complete corrections,
    instructions, decisions, failure evidence, code, source references and
    conflicting values. Log failures from the same message are also recorded
    in order. Earlier summary facts are carried forward unchanged.

    Args:
        units: Units in history order.
        importance: Importance by unit ID.
        preservation: Preservation level by unit ID.
        contradictions: Detected contradictions.
        carried: Facts recorded by the summaries in the history.

    Returns:
        Unique facts in history order.
    """
    facts: dict[str, Fact] = {}
    failures: dict[int, list[str]] = {}
    replaced = {
        match.group("value").strip().casefold()
        for unit in units
        if "user_correction" in importance[unit.unit_id].reasons
        for match in _REPLACED_VALUE.finditer(normalize_apostrophes(unit.text))
    }

    def add(fact: Fact) -> None:
        if fact.statement.casefold() not in replaced:
            facts.setdefault(fact.statement, fact)

    for fact in carried:
        add(fact)
    for unit in units:
        if preservation[unit.unit_id] is not Preservation.MUST:
            continue
        for identifier in unit.identifiers:
            add(Fact(identifier, (identifier,)))
        reasons = importance[unit.unit_id].reasons
        text = normalize_apostrophes(unit.text)
        if (
            "user_correction" in reasons
            and (match := CORRECTION.search(text))
            and (sentence := _sentence(text, match))
        ):
            add(Fact(f'User correction: "{sentence}"', (sentence,)))
        if (
            "active_constraint" in reasons
            and (match := CONSTRAINT.search(text))
            and (sentence := _sentence(text, match))
        ):
            add(Fact(f'User instruction: "{sentence}"', (sentence,)))
        if (
            "decision" in reasons
            and (match := DECISION.search(text))
            and (sentence := _sentence(text, match))
        ):
            add(Fact(f'Decision: "{sentence}"', (sentence,)))
        if "failure_details" in reasons:
            for evidence in _failure_evidence(unit):
                add(Fact(f"Failure evidence: {evidence}", (evidence,)))
                if unit.kind == Kind.LOG:
                    failures.setdefault(unit.message_index, []).append(evidence)
        if "code_evidence" in reasons and (code := unit.text.strip()):
            add(Fact(f"Code evidence:\n{code}", (code,)))
        if "source_reference" in reasons:
            urls = tuple(
                identifier
                for identifier in unit.identifiers
                if identifier.startswith(("http://", "https://"))
            )
            for line in unit.text.splitlines():
                if any(url in line for url in urls):
                    evidence = line.strip()
                    add(Fact(f"Source evidence: {evidence}", (evidence,)))
    for contradiction in contradictions:
        add(
            Fact(
                f"Conflicting values reported for {contradiction.key}: "
                f"{contradiction.value_a} (earlier) vs {contradiction.value_b} (later)",
                (contradiction.value_a, contradiction.value_b),
            )
        )
    for entries in failures.values():
        if len(entries) > 1:
            sequence = "\n".join(entries)
            add(Fact(f"Failure sequence:\n{sequence}", (sequence,)))
    return tuple(facts.values())
