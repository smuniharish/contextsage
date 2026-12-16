"""Model budgets and extension points for multi-pass context reduction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, override

from contextsage.errors import ConfigurationError

if TYPE_CHECKING:
    from contextsage.messages import Message

__all__ = [
    "GroupAssignment",
    "GroupedReduction",
    "GroupedReductionConfig",
    "GroupingPolicy",
    "HierarchicalReduction",
    "MessageGrouping",
    "ModelBudget",
    "ReductionChunk",
    "ReductionPlan",
    "ReductionStrategy",
    "SequentialReduction",
    "SourceRange",
]

type LimitKind = Literal["input", "context"]
type GroupOrder = Literal["timeline", "grouped"]


@dataclass(frozen=True, slots=True)
class ModelBudget:
    """A model's input limit or combined input/output context window.

    Args:
        limit: Maximum input tokens, or the combined context-window size.
        kind: ``"input"`` for an input-only limit; ``"context"`` for a
            combined input/output window.
        reserved_output_tokens: Response tokens reserved from a combined
            context window. Input-only limits must not specify a reservation.
        overhead_tokens: Input tokens not represented by the counted messages,
            such as provider framing or tool schemas.
        safety_margin: Fraction of ``limit`` kept free as a buffer.

    Raises:
        ConfigurationError: If the budget is invalid or leaves no input room.
    """

    limit: int
    kind: LimitKind = "input"
    reserved_output_tokens: int = 0
    overhead_tokens: int = 0
    safety_margin: float = 0.0

    def __post_init__(self) -> None:
        for name in ("limit", "reserved_output_tokens", "overhead_tokens"):
            value = getattr(self, name)
            minimum = 1 if name == "limit" else 0
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ConfigurationError(f"budget {name} must be an integer >= {minimum}")
        if self.kind not in ("input", "context"):
            raise ConfigurationError("budget kind must be 'input' or 'context'")
        if self.kind == "input" and self.reserved_output_tokens:
            raise ConfigurationError("an input-only budget cannot reserve output tokens")
        if (
            isinstance(self.safety_margin, bool)
            or not isinstance(self.safety_margin, (int, float))
            or not 0 <= self.safety_margin < 1
        ):
            raise ConfigurationError("budget safety_margin must be a number in [0, 1)")
        if self.available_tokens <= 0:
            raise ConfigurationError("the model budget leaves no room for input")

    @property
    def available_tokens(self) -> int:
        """Return the tokens available for counted messages."""
        return (
            self.limit
            - self.reserved_output_tokens
            - self.overhead_tokens
            - round(self.limit * self.safety_margin)
        )


@dataclass(frozen=True, slots=True)
class SourceRange:
    """A half-open range of characters in one original message."""

    message_index: int
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class GroupAssignment:
    """Assign a message or part of its text to a caller-defined group.

    ``end=None`` means the end of the message. Positions refer to the
    messages received by the grouping policy and are zero-based.
    """

    message_index: int
    group_id: str
    start: int = 0
    end: int | None = None


class GroupingPolicy(ABC):
    """Assign source ranges to task, source, section or other groups."""

    @abstractmethod
    async def assign(self, messages: Sequence[Message]) -> Sequence[GroupAssignment]:
        """Return non-overlapping assignments for the supplied history."""


class MessageGrouping(GroupingPolicy):
    """Group messages by their explicit ``Message.group_id`` values."""

    @override
    async def assign(self, messages: Sequence[Message]) -> Sequence[GroupAssignment]:
        return tuple(
            GroupAssignment(index, message.group_id)
            for index, message in enumerate(messages)
            if message.group_id is not None
        )


@dataclass(frozen=True, slots=True)
class ReductionChunk:
    """Content-free description of a chunk offered to a reduction strategy.

    ``run`` identifies a contiguous group run in the source timeline. Source
    ranges refer to the prepared history, before model summarization.
    """

    tokens: int
    sources: tuple[SourceRange, ...]
    group_id: str | None = None
    run: int = 0
    barrier: int = 0
    is_summary: bool = False
    locked: bool = False


@dataclass(frozen=True, slots=True)
class ReductionPlan:
    """Groups of zero-based chunk indexes to summarize in one planning step.

    Every group is nonempty; groups must not overlap. Chunks omitted from the
    plan remain untouched. The engine validates all plans and model requests.
    """

    groups: tuple[tuple[int, ...], ...]
    concurrent: bool = False


class ReductionStrategy(ABC):
    """Plan reduction steps; the engine owns model calls and safety checks."""

    @property
    def name(self) -> str:
        """Return the content-free strategy name used in events."""
        return type(self).__name__

    @abstractmethod
    async def plan(self, chunks: Sequence[ReductionChunk]) -> ReductionPlan:
        """Choose disjoint groups of chunks to reduce next."""


class SequentialReduction(ReductionStrategy):
    """Fold a chronological prefix into one summary and stop when it fits."""

    @override
    async def plan(self, chunks: Sequence[ReductionChunk]) -> ReductionPlan:
        for index, chunk in enumerate(chunks):
            if chunk.locked or chunk.is_summary:
                continue
            if (
                index > 0
                and chunks[index - 1].is_summary
                and not chunks[index - 1].locked
                and chunks[index - 1].run == chunk.run
            ):
                return ReductionPlan(((index - 1, index),))
            if (
                index + 1 < len(chunks)
                and not chunks[index + 1].locked
                and chunks[index + 1].run == chunk.run
            ):
                return ReductionPlan(((index, index + 1),))
            return ReductionPlan(((index,),))
        for index, chunk in enumerate(chunks[:-1]):
            following = chunks[index + 1]
            if (
                not chunk.locked
                and not following.locked
                and chunk.is_summary
                and following.is_summary
                and chunk.run == following.run
            ):
                return ReductionPlan(((index, index + 1),))
        for index, chunk in enumerate(chunks):
            if not chunk.locked:
                return ReductionPlan(((index,),))
        return ReductionPlan(())


class HierarchicalReduction(ReductionStrategy):
    """Summarize chunks, then recursively merge adjacent summaries."""

    @override
    async def plan(self, chunks: Sequence[ReductionChunk]) -> ReductionPlan:
        originals = tuple(
            (index,)
            for index, chunk in enumerate(chunks)
            if not chunk.is_summary and not chunk.locked
        )
        if originals:
            return ReductionPlan(originals, concurrent=True)
        groups: list[tuple[int, ...]] = []
        index = 0
        while index < len(chunks):
            chunk = chunks[index]
            if chunk.locked:
                index += 1
                continue
            if (
                index + 1 < len(chunks)
                and not chunks[index + 1].locked
                and chunks[index + 1].run == chunk.run
            ):
                groups.append((index, index + 1))
                index += 2
            else:
                groups.append((index,))
                index += 1
        # Re-summarizing a lone summary only paraphrases it, so do so only when nothing can merge.
        merges = tuple(group for group in groups if len(group) > 1)
        return ReductionPlan(merges or tuple(groups), concurrent=True)


@dataclass(frozen=True, slots=True, kw_only=True)
class GroupedReductionConfig:
    """Configuration of a `GroupedReduction`.

    Attributes:
        grouping: Assigns groups. Defaults to `MessageGrouping`.
        inner: Sequential or hierarchical reduction within each group. The
            default is `SequentialReduction`.
        order: Preserve contiguous timeline runs, or explicitly opt into
            consolidating noncontiguous runs by group.
        dependencies: Additional prior groups to provide as reference context
            for each group. Prior context from the same group is always carried.
            Future content is never supplied to an earlier timeline run. Stored
            as a read-only mapping of de-duplicated tuples.

    Raises:
        ConfigurationError: If the grouping, inner strategy, order or
            dependencies are invalid.
    """

    grouping: GroupingPolicy = field(default_factory=MessageGrouping)
    inner: SequentialReduction | HierarchicalReduction = field(default_factory=SequentialReduction)
    order: GroupOrder = "timeline"
    dependencies: Mapping[str, Sequence[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.grouping, GroupingPolicy):
            raise ConfigurationError("grouping must be a GroupingPolicy")
        if not isinstance(self.inner, (SequentialReduction, HierarchicalReduction)):
            raise ConfigurationError("grouped inner must be sequential or hierarchical")
        if self.order not in ("timeline", "grouped"):
            raise ConfigurationError("group order must be 'timeline' or 'grouped'")
        if not isinstance(self.dependencies, Mapping) or any(
            not isinstance(key, str)
            or not key.strip()
            or isinstance(values, (str, bytes))
            or not isinstance(values, Sequence)
            or any(not isinstance(value, str) or not value.strip() for value in values)
            for key, values in self.dependencies.items()
        ):
            raise ConfigurationError("group dependencies must map group names to group sequences")
        object.__setattr__(
            self,
            "dependencies",
            MappingProxyType(
                {key: tuple(dict.fromkeys(values)) for key, values in self.dependencies.items()}
            ),
        )


class GroupedReduction(ReductionStrategy):
    """Reduce explicit groups without inferring topic membership.

    Args:
        config: Grouping, inner strategy, order and dependencies. Defaults to
            `GroupedReductionConfig()`.

    Raises:
        ConfigurationError: If ``config`` is not a `GroupedReductionConfig`.
    """

    def __init__(self, config: GroupedReductionConfig | None = None) -> None:
        if config is None:
            config = GroupedReductionConfig()
        if not isinstance(config, GroupedReductionConfig):
            raise ConfigurationError("config must be a contextsage.GroupedReductionConfig")
        self._config = config

    @property
    def config(self) -> GroupedReductionConfig:
        """The immutable configuration this strategy was created with."""
        return self._config

    @override
    async def plan(self, chunks: Sequence[ReductionChunk]) -> ReductionPlan:
        order = self._config.order
        groups: dict[tuple[str | None, int], list[int]] = {}
        for index, chunk in enumerate(chunks):
            if chunk.locked:
                continue
            key = (chunk.group_id, chunk.run if order == "timeline" else chunk.barrier)
            groups.setdefault(key, []).append(index)
        planned: list[tuple[int, ...]] = []
        for indexes in groups.values():
            candidates = [
                (
                    replace(chunks[index], run=chunks[index].barrier)
                    if order == "grouped"
                    else chunks[index]
                )
                for index in indexes
            ]
            inner = await self._config.inner.plan(candidates)
            planned.extend(tuple(indexes[index] for index in group) for group in inner.groups)
        # Lone summaries are rewritten only when no group has new content or merges left.
        productive = tuple(
            group for group in planned if len(group) > 1 or not chunks[group[0]].is_summary
        )
        return ReductionPlan(productive or tuple(planned), concurrent=False)
