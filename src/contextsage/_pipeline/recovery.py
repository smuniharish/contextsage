"""Restating facts that a summary did not retain."""

from __future__ import annotations

from typing import TYPE_CHECKING

from contextsage._pipeline.lineage import summary_message
from contextsage._pipeline.validation import canonical, is_stated

if TYPE_CHECKING:
    from collections.abc import Sequence

    from contextsage.messages import Fact, Message

FACTS_HEADING = "Facts preserved verbatim from the earlier conversation:"


def _concise(facts: Sequence[Fact]) -> list[Fact]:
    """Drop facts that the statement of another restated fact already states.

    Longer statements are considered first, so a correction sentence absorbs
    the identifier it mentions rather than the other way round.
    """
    stated: list[str] = []
    kept: set[Fact] = set()
    for fact in sorted(facts, key=lambda fact: len(fact.statement), reverse=True):
        if not any(is_stated(fact, statement) for statement in stated):
            kept.add(fact)
            stated.append(canonical(fact.statement))
    return [fact for fact in facts if fact in kept]


def facts_block(facts: Sequence[Fact]) -> str:
    """Render facts as a bulleted section, stating each fact once."""
    return f"{FACTS_HEADING}\n{_bullets(facts)}"


def _bullets(facts: Sequence[Fact]) -> str:
    return "\n".join(f"- {fact.statement}" for fact in _concise(facts))


def _with_facts(message: Message, facts: Sequence[Fact]) -> str:
    """Append the facts to the message's facts section, adding one if it has none.

    A new section is appended when merging would move a protected span.
    """
    content = message.content
    appended = f"{content}\n\n{facts_block(facts)}"
    start = content.rfind(FACTS_HEADING)
    if start < 0:
        return appended
    lines = content[start:].split("\n")
    end = 1
    while end < len(lines) and lines[end].startswith("- "):
        end += 1
    section = "\n".join([*lines[:end], _bullets(facts)])
    insert_at = start + len("\n".join(lines[:end]))
    if any(span.end > insert_at for span in message.protected_spans):
        return appended
    rest = "\n".join(lines[end:])
    return content[:start] + section + (f"\n{rest}" if end < len(lines) else "")


def _insert_after_system(
    messages: Sequence[Message], message: Message
) -> tuple[list[Message], int]:
    index = 0
    while index < len(messages) and messages[index].role == "system":
        index += 1
    return [*messages[:index], message, *messages[index:]], index


def restate(messages: Sequence[Message], facts: Sequence[Fact]) -> list[Message]:
    """Add the facts to the summary message, or insert a summary if there is none.

    The facts go into the existing summary rather than a new trailing message,
    so the history keeps a valid turn order and never ends with an assistant
    message the model would continue.

    Returns:
        The messages with the facts restated.
    """
    for index, message in enumerate(messages):
        if message.is_summary and message.rewritable:
            updated = message.with_content(_with_facts(message, facts))
            return [*messages[:index], updated, *messages[index + 1 :]]
    return _insert_after_system(messages, summary_message(facts_block(facts)))[0]
