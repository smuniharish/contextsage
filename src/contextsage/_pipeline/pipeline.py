"""Analysis and deterministic compaction of a history before summarization."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from typing import TYPE_CHECKING

from contextsage._pipeline.importance import score
from contextsage._pipeline.lineage import carried_facts
from contextsage._pipeline.models import Analysis, Kind, Prepared
from contextsage._pipeline.preservation import classify, extract_facts
from contextsage._pipeline.reconstruction import rebuild
from contextsage._pipeline.relationships import find_contradictions
from contextsage._pipeline.transformation import compact, plan
from contextsage._pipeline.validation import canonical, contains, validate
from contextsage.messages import Fact

if TYPE_CHECKING:
    from collections.abc import Sequence

    from contextsage._pipeline.decomposition import Decomposer
    from contextsage._pipeline.models import Unit
    from contextsage.contracts import PreservationPolicy
    from contextsage.messages import Message

logger = logging.getLogger("contextsage")


def _retain_facts(
    messages: Sequence[Message],
    units: Sequence[Unit],
    replacements: dict[str, str],
    facts: Sequence[Fact],
) -> tuple[list[Message], int]:
    compacted = rebuild(messages, units, replacements)
    if not replacements or not facts:
        return compacted, len(replacements)

    missing = validate(compacted, facts).missing
    if not missing:
        return compacted, len(replacements)
    originally_missing = set(validate(messages, facts).missing)
    present = tuple(fact for fact in facts if fact not in originally_missing)
    if originally_missing:
        parts = tuple(
            Fact(fact.statement, (part,))
            for fact in facts
            if fact in originally_missing
            for part in fact.required
        )
        absent_parts = set(validate(messages, parts).missing)
        present += tuple(part for part in parts if part not in absent_parts)
        missing = validate(compacted, present).missing
    safe = dict(replacements)
    focus = missing
    while missing:
        required = {canonical(part) for fact in focus for part in fact.required}
        # A cascading loss widens the next pass to every originally present fact.
        focus = present
        before = len(safe)
        for unit in units:
            if unit.unit_id in safe:
                original = canonical(unit.text)
                rewritten = canonical(safe[unit.unit_id])
                if any(
                    contains(original, part) and not contains(rewritten, part) for part in required
                ):
                    del safe[unit.unit_id]
        if len(safe) == before:
            changed = {unit.message_index for unit in units if unit.unit_id in safe}
            restore: set[int] = set()
            for index in changed:
                original = canonical(messages[index].content)
                rewritten = canonical(compacted[index].content)
                if any(
                    contains(original, part) and not contains(rewritten, part) for part in required
                ):
                    restore.add(index)
            safe = {
                unit.unit_id: safe[unit.unit_id]
                for unit in units
                if unit.unit_id in safe and unit.message_index not in restore
            }
            if len(safe) == before:
                logger.warning("contextsage skipped compaction to preserve required facts")
                return list(messages), 0
        compacted = rebuild(messages, units, safe)
        missing = validate(compacted, present).missing
    return compacted, len(safe)


class Pipeline:
    """Decomposes, scores and compacts a history.

    Args:
        decomposer: Splits messages into content units.
        policy: The preservation policy.
    """

    def __init__(self, decomposer: Decomposer, policy: PreservationPolicy) -> None:
        self._decomposer = decomposer
        self._policy = policy

    async def prepare(self, messages: Sequence[Message]) -> Prepared:
        """Analyze the history and compact what can be compacted safely.

        Args:
            messages: The full history.

        Returns:
            The compacted history and its analysis.
        """
        units = await self._decomposer.decompose(messages)
        return await asyncio.to_thread(self._prepare_units, messages, units)

    def _prepare_units(self, messages: Sequence[Message], units: tuple[Unit, ...]) -> Prepared:
        unparsed = {unit.message_index for unit in units if unit.kind == Kind.UNPARSED}
        messages = tuple(
            replace(message, rewritable=False) if index in unparsed else message
            for index, message in enumerate(messages)
        )
        importance = score(units)
        contradictions = find_contradictions(units)
        preservation = classify(units, importance, contradictions, self._policy)
        facts = extract_facts(
            units,
            importance,
            preservation,
            contradictions,
            carried=carried_facts(messages),
        )
        mode = self._policy.json_compaction
        replacements = {
            unit.unit_id: text
            for unit, lossy in plan(units, preservation, messages)
            if (text := compact(unit, mode=mode, lossy=lossy)) is not None
        }
        compacted, compacted_units = _retain_facts(messages, units, replacements, facts)
        return Prepared(
            messages=compacted,
            analysis=Analysis(
                units=units,
                importance=importance,
                preservation=preservation,
                contradictions=contradictions,
                facts=facts,
            ),
            compacted_units=compacted_units,
        )
