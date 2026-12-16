"""The structured event emitted for every summarization."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Literal

from contextsage._frozen import FrozenDict
from contextsage.errors import ConfigurationError

__all__ = ["RecoveryStatus", "SummarizationEvent", "ValidationStatus"]

type ValidationStatus = Literal["passed", "failed_recovered"]
"""Outcome of checking the rewritten history.

- ``passed``: every must-preserve fact survived and every tool result still
  follows its tool call. Compaction alone always passes, because it never
  removes must-preserve content.
- ``failed_recovered``: facts were missing and ContextSage restated them.
"""

type RecoveryStatus = Literal["none_needed", "restated_facts"]
"""What ContextSage did after successful validation.

- ``none_needed``: nothing was missing.
- ``restated_facts``: missing facts were added verbatim to the summary message.
"""


@dataclass(frozen=True, slots=True, kw_only=True)
class SummarizationEvent:
    """Aggregate, content-free record of one summarization.

    One event is delivered to the configured `contextsage.EventSink` each
    time the engine rewrites the message history; the default sink logs it to
    the ``contextsage`` logger at ``INFO`` level. Events contain counts,
    ratios and statuses only: never message content, tool output or
    credentials.

    Attributes:
        summary_id: Message ID of the summary that now opens the history, or
            ``None`` when only deterministic compaction was applied.
        generation: How many summaries this one descends from: 1 for a first
            summary, 2 for a summary of a summary, and 0 when no summary was
            produced.
        thread_id: Conversation thread the summary belongs to, if the caller
            named one.
        trigger_reason: Why summarization ran.
        input_messages: Messages in the history before summarization.
        input_tokens: Tokens in the history before summarization.
        available_tokens: Input tokens available under the configured budget.
        overflow_tokens: Tokens over the trigger threshold or budget.
        prepared_tokens: Tokens after deterministic compaction, before the
            summary model ran.
        output_messages: Messages in the rewritten history.
        output_tokens: Tokens in the rewritten history.
        compression_ratio: ``output_tokens / input_tokens``.
        compacted_units: Content units that were compacted deterministically.
        must_preserve_units: Content units classified as must-preserve.
        must_preserve_facts: Literal facts that validation required.
        content_kinds: Number of content units per kind, such as ``json`` or
            ``log``.
        validation_status: See `ValidationStatus`.
        recovery_status: See `RecoveryStatus`.
        policy: Name of the preservation policy in effect.
        latency_ms: Wall-clock time spent summarizing, in milliseconds.
        strategy: Reduction strategy name.
        model_calls: Summary-model calls made during this reduction.
        reduction_passes: Strategy planning passes.
        source_chunks: Initial source chunks considered by the strategy.
        max_request_tokens: Largest complete summary request, as counted by
            the configured summary counter.
        early_stopped: Whether original rewritable messages remain untouched.

    Raises:
        ConfigurationError: If ``content_kinds`` is not a mapping of
            non-empty kind names to non-negative integer counts. The mapping
            is copied and stored read-only.
    """

    summary_id: str | None
    generation: int
    thread_id: str | None
    trigger_reason: str
    input_messages: int
    input_tokens: int
    available_tokens: int
    overflow_tokens: int
    prepared_tokens: int
    output_messages: int
    output_tokens: int
    compression_ratio: float
    compacted_units: int
    must_preserve_units: int
    must_preserve_facts: int
    content_kinds: Mapping[str, int] = field(default_factory=FrozenDict)
    validation_status: ValidationStatus
    recovery_status: RecoveryStatus
    policy: str
    latency_ms: float
    strategy: str = "SequentialReduction"
    model_calls: int = 0
    reduction_passes: int = 0
    source_chunks: int = 0
    max_request_tokens: int = 0
    early_stopped: bool = False

    def __post_init__(self) -> None:
        kinds = self.content_kinds
        if not isinstance(kinds, Mapping):
            raise ConfigurationError("content_kinds must be a mapping")
        for kind, count in kinds.items():
            if not isinstance(kind, str) or not kind:
                raise ConfigurationError("content_kinds keys must be non-empty strings")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ConfigurationError("content_kinds counts must be non-negative integers")
        object.__setattr__(self, "content_kinds", FrozenDict(kinds))

    def as_dict(self) -> dict[str, object]:
        """Return the event as a JSON-compatible dictionary.

        Returns:
            Every field, with ``content_kinds`` as a new plain dictionary.
        """
        record = {item.name: getattr(self, item.name) for item in fields(self)}
        record["content_kinds"] = dict(self.content_kinds)
        return record
