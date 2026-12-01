"""Summary message identity, summary-of-summary lineage and carried facts.

Lineage is stored on the summary message itself (`contextsage.SummaryLineage`),
so it survives checkpoints and needs no state in the engine.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import uuid4

from contextsage._pipeline.validation import canonical, is_stated
from contextsage.errors import ReductionError
from contextsage.messages import Message, SummaryLineage

if TYPE_CHECKING:
    from collections.abc import Sequence

    from contextsage.messages import Fact


def new_summary_id() -> str:
    """Return a fresh, unique summary message ID."""
    return f"contextsage-summary-{uuid4().hex}"


def summary_message(text: str) -> Message:
    """Create an unstamped summary message; `stamp` gives it its identity."""
    return Message("user", text, lineage=SummaryLineage(summary_id=""))


def stamp(
    message: Message,
    *,
    summary_id: str,
    generation: int,
    source_summary_ids: tuple[str, ...],
    facts: Sequence[Fact],
    protected_texts: Sequence[str] = (),
) -> Message:
    """Return ``message`` with its ID and lineage set.

    Args:
        message: The summary message.
        summary_id: The ID to give it.
        generation: Its generation.
        source_summary_ids: IDs of the earlier summaries it replaced.
        facts: The facts the rewritten history had to keep. Later
            summarizations require them again, after the messages they came
            from are gone.
        protected_texts: Exact text that later summaries must retain.

    Returns:
        A copy of the message.
    """
    return Message(
        "user",
        message.content,
        id=summary_id,
        name=message.name,
        lineage=SummaryLineage(
            summary_id=summary_id,
            generation=generation,
            source_summary_ids=source_summary_ids,
            facts=tuple(facts),
            protected_texts=tuple(protected_texts),
        ),
    )


def carried_facts(messages: Sequence[Message]) -> tuple[Fact, ...]:
    """Return the facts recorded by the summaries in ``messages``, in order.

    A malformed fact, for example from an edited checkpoint, fails instead of
    silently dropping its preservation requirement.
    """
    facts: list[Fact] = []
    for message in messages:
        if message.lineage is None:
            continue
        for fact in message.lineage.facts:
            if not is_stated(fact, canonical(fact.statement)):
                raise ReductionError("summary lineage contains an inconsistent fact")
            facts.append(fact)
    return tuple(facts)
