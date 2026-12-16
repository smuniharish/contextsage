"""The framework-neutral message model ContextSage summarizes.

Every agent framework has its own message classes. ContextSage works on
`Message`, and a `contextsage.FrameworkAdapter` converts in both directions,
so the same engine serves LangChain, Agno, CrewAI or an in-house loop.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Literal, cast, get_args

from contextsage._frozen import FrozenDict, JSONValue, freeze_json, thaw_json
from contextsage.errors import ConfigurationError

__all__ = ["Fact", "Message", "ProtectedSpan", "Role", "SummaryLineage", "ToolCall"]

type Role = Literal["system", "user", "assistant", "tool"]
"""Who wrote a message: the system prompt, the user, the agent's model or a tool."""

_ROLES = frozenset(get_args(Role.__value__))


@dataclass(frozen=True, slots=True)
class ToolCall:
    """One tool invocation requested by an assistant message.

    The arguments are validated and deep-copied on construction and stored
    read-only: nested mappings become read-only dictionaries and lists become
    tuples, so neither the caller's input nor the stored value can change the
    call after it is created. Use `copy_arguments` for an independent mutable
    copy to hand to a framework.

    Attributes:
        id: Identifier that the matching tool result refers to.
        name: Tool name.
        arguments: JSON tool arguments: ``None``, strings, booleans,
            integers, finite floats, and lists, tuples and string-keyed
            mappings of those values, nested at most 256 containers deep.

    Raises:
        ConfigurationError: If ``id`` or ``name`` is not a string, or the
            arguments are not a JSON object as described above.
    """

    id: str
    name: str
    arguments: Mapping[str, object] = field(default_factory=FrozenDict)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not isinstance(self.name, str):
            raise ConfigurationError("tool call id and name must be strings")
        if not isinstance(self.arguments, Mapping):
            raise ConfigurationError("tool call arguments must be a mapping")
        object.__setattr__(self, "arguments", freeze_json(self.arguments, path="arguments"))

    def copy_arguments(self) -> dict[str, object]:
        """Return an independent, mutable, JSON-compatible deep copy of the arguments."""
        return cast("dict[str, object]", thaw_json(cast("JSONValue", self.arguments)))


@dataclass(frozen=True, slots=True)
class Fact:
    """Information a rewritten history must still contain.

    Attributes:
        statement: The text restated verbatim if the fact goes missing.
        required: Strings that must all appear in a single message, as whole
            words and ignoring case, whitespace and apostrophe style, for the
            fact to count as preserved.
    """

    statement: str
    required: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.statement, str) or not self.statement.strip():
            raise ConfigurationError("fact statement must be a nonempty string")
        if (
            not isinstance(self.required, tuple)
            or not self.required
            or not all(isinstance(item, str) and item.strip() for item in self.required)
        ):
            raise ConfigurationError("fact required must be a nonempty tuple of nonempty strings")


@dataclass(frozen=True, slots=True)
class ProtectedSpan:
    """A half-open range of message text that must survive exactly.

    The start and end are zero-based character offsets, not byte offsets.
    """

    start: int
    end: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.start, bool)
            or not isinstance(self.start, int)
            or isinstance(self.end, bool)
            or not isinstance(self.end, int)
            or self.start < 0
            or self.end <= self.start
        ):
            raise ConfigurationError("protected span must have 0 <= start < end")


@dataclass(frozen=True, slots=True)
class SummaryLineage:
    """Identity and ancestry of a summary message.

    Lineage travels with the summary message, so it survives checkpoints and
    needs no state in the engine.

    Attributes:
        summary_id: The summary message ID.
        generation: 1 for a first summary, 2 for a summary of a summary, and
            so on.
        source_summary_ids: IDs of the earlier summaries this one replaced.
        facts: Facts that later summarizations must keep, after the messages
            they came from are gone.
        protected_texts: Exact text that later summarizations must retain.
    """

    summary_id: str
    generation: int = 1
    source_summary_ids: tuple[str, ...] = ()
    facts: tuple[Fact, ...] = ()
    protected_texts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.summary_id, str):
            raise ConfigurationError("summary lineage summary_id must be a string")
        if (
            isinstance(self.generation, bool)
            or not isinstance(self.generation, int)
            or self.generation <= 0
        ):
            raise ConfigurationError("summary lineage generation must be a positive integer")
        if not isinstance(self.source_summary_ids, tuple) or not all(
            isinstance(item, str) and item for item in self.source_summary_ids
        ):
            raise ConfigurationError("summary lineage source_summary_ids must be nonempty strings")
        if not isinstance(self.facts, tuple) or not all(
            isinstance(item, Fact) for item in self.facts
        ):
            raise ConfigurationError("summary lineage facts must be a tuple of Fact objects")
        if not isinstance(self.protected_texts, tuple) or not all(
            isinstance(item, str) and item for item in self.protected_texts
        ):
            raise ConfigurationError("summary lineage protected_texts must be nonempty strings")

    def to_dict(self) -> dict[str, object]:
        """Return the lineage as a JSON-compatible dictionary.

        Framework adapters store this dictionary in the native message's
        metadata and read it back with `from_dict`.
        """
        return {
            "summary_id": self.summary_id,
            "generation": self.generation,
            "source_summary_ids": list(self.source_summary_ids),
            "facts": [
                {"statement": fact.statement, "required": list(fact.required)}
                for fact in self.facts
            ],
            "protected_texts": list(self.protected_texts),
        }

    @classmethod
    def from_dict(cls, record: object, *, summary_id: str) -> SummaryLineage:
        """Read and validate a lineage record written by `to_dict`.

        Args:
            record: The stored record, of any type.
            summary_id: The ID of the message the record belongs to, if known.

        Returns:
            The lineage.

        Raises:
            ConfigurationError: If a lineage field is missing, malformed, or inconsistent.
        """
        if not isinstance(record, Mapping):
            raise ConfigurationError("summary lineage must be a mapping")
        recorded_id = record.get("summary_id")
        generation = record.get("generation")
        sources = record.get("source_summary_ids")
        facts = record.get("facts")
        protected = record.get("protected_texts")
        if not isinstance(recorded_id, str) or not recorded_id:
            raise ConfigurationError("summary lineage summary_id must be a nonempty string")
        if summary_id and recorded_id != summary_id:
            raise ConfigurationError("summary lineage summary_id does not match the message")
        if isinstance(generation, bool) or not isinstance(generation, int) or generation <= 0:
            raise ConfigurationError("summary lineage generation must be a positive integer")
        if not isinstance(sources, (list, tuple)) or not all(
            isinstance(item, str) and item for item in sources
        ):
            raise ConfigurationError("summary lineage source_summary_ids must be nonempty strings")
        if not isinstance(facts, (list, tuple)):
            raise ConfigurationError("summary lineage facts must be a list")
        if not isinstance(protected, (list, tuple)) or not all(
            isinstance(text, str) and text for text in protected
        ):
            raise ConfigurationError("summary lineage protected_texts must be nonempty strings")
        return cls(
            summary_id=recorded_id,
            generation=generation,
            source_summary_ids=tuple(sources),
            facts=tuple(_recorded_fact(entry) for entry in facts),
            protected_texts=tuple(protected),
        )


def _recorded_fact(entry: object) -> Fact:
    if not isinstance(entry, Mapping):
        raise ConfigurationError("summary lineage facts must be mappings")
    statement = entry.get("statement")
    required = entry.get("required")
    if (
        not isinstance(statement, str)
        or not statement.strip()
        or not isinstance(required, (list, tuple))
        or not required
        or not all(isinstance(item, str) and item.strip() for item in required)
    ):
        raise ConfigurationError(
            "summary lineage fact must contain a statement and required strings"
        )
    return Fact(statement, tuple(required))


@dataclass(frozen=True, slots=True)
class Message:
    """One message of an agent's history.

    Attributes:
        role: ``"system"``, ``"user"``, ``"assistant"`` or ``"tool"``.
        content: The message text. For multimodal content, the text parts.
        id: Stable message ID; provenance links refer to it.
        name: Optional author name, such as the agent of a multi-agent swarm.
        tool_calls: Tool invocations requested by an assistant message.
        tool_call_id: For a tool result, the ID of the call it answers.
        rewritable: Whether ContextSage may rewrite ``content``. Adapters set
            it to ``False`` for content that is not plain text, such as image
            blocks, so it is never compacted.
        lineage: Set on summary messages; see `SummaryLineage`.
        group_id: Optional explicit task, source or section group.
        protected_spans: Ranges of ``content`` that must be retained exactly.
        native: The framework's own message object, for adapters to update
            instead of rebuilding. Ignored by ContextSage and by equality.

    Raises:
        ConfigurationError: If ``role`` is unknown or ``content`` is not a string.
    """

    role: Role
    content: str
    id: str | None = None
    name: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    rewritable: bool = True
    lineage: SummaryLineage | None = None
    group_id: str | None = None
    protected_spans: tuple[ProtectedSpan, ...] = ()
    native: object = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.role, str) or self.role not in _ROLES:
            raise ConfigurationError(f"role must be one of {sorted(_ROLES)}, got {self.role!r}")
        if not isinstance(self.content, str):
            raise ConfigurationError("content must be a string")
        if self.id is not None and not isinstance(self.id, str):
            raise ConfigurationError("id must be a string or None")
        if self.name is not None and not isinstance(self.name, str):
            raise ConfigurationError("name must be a string or None")
        if not isinstance(self.tool_calls, tuple) or not all(
            isinstance(call, ToolCall) for call in self.tool_calls
        ):
            raise ConfigurationError("tool_calls must be a tuple of ToolCall objects")
        if self.tool_calls and self.role != "assistant":
            raise ConfigurationError("tool_calls are only valid on assistant messages")
        if self.tool_call_id is not None and not isinstance(self.tool_call_id, str):
            raise ConfigurationError("tool_call_id must be a string or None")
        if not isinstance(self.rewritable, bool):
            raise ConfigurationError("rewritable must be a bool")
        if self.lineage is not None and not isinstance(self.lineage, SummaryLineage):
            raise ConfigurationError("lineage must be a SummaryLineage or None")
        if self.group_id is not None and (
            not isinstance(self.group_id, str) or not self.group_id.strip()
        ):
            raise ConfigurationError("group_id must be a nonempty string or None")
        if not isinstance(self.protected_spans, tuple) or not all(
            isinstance(span, ProtectedSpan) and span.end <= len(self.content)
            for span in self.protected_spans
        ):
            raise ConfigurationError("protected_spans must be ranges within the message content")

    @property
    def is_summary(self) -> bool:
        """Whether the message is a summary of earlier history."""
        return self.lineage is not None

    def with_content(self, content: str) -> Message:
        """Return a copy with new ``content``, keeping protected spans intact."""
        if any(
            content[span.start : span.end] != self.content[span.start : span.end]
            for span in self.protected_spans
        ):
            raise ConfigurationError("new content changes a protected span")
        return replace(self, content=content)
