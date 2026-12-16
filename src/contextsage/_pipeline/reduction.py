"""Budgeted, structure-aware execution of reduction strategies."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING

from parsefabric import ChatMessage

from contextsage._pipeline.lineage import new_summary_id, stamp, summary_message
from contextsage._pipeline.recovery import restate
from contextsage._pipeline.summary import summary_text, transcript
from contextsage._pipeline.validation import orphaned_tool_results, validate
from contextsage.errors import ConfigurationError, ReductionError
from contextsage.messages import Message, ProtectedSpan, SummaryLineage
from contextsage.reduction import (
    GroupAssignment,
    GroupedReduction,
    ReductionChunk,
    ReductionPlan,
    SequentialReduction,
    SourceRange,
)

if TYPE_CHECKING:
    from parsefabric import LanguageModel

    from contextsage._pipeline.models import Unit
    from contextsage.contracts import TokenCounter
    from contextsage.messages import Fact
    from contextsage.reduction import ModelBudget, ReductionStrategy


@dataclass(frozen=True, slots=True)
class ReductionRecord:
    """The sources used to produce an intermediate or final summary."""

    summary_id: str
    source_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReductionResult:
    """A verified reduced history and its content-free execution statistics."""

    messages: tuple[Message, ...]
    records: tuple[ReductionRecord, ...]
    model_calls: int
    passes: int
    chunks: int
    max_request_tokens: int
    facts_restated: bool


@dataclass(frozen=True, slots=True)
class _Item:
    messages: tuple[Message, ...]
    sources: tuple[SourceRange, ...]
    group_id: str | None
    source_index: int | None = None
    start: int = 0
    end: int = 0
    generated: bool = False
    hard: bool = False
    kept: bool = False
    reference: bool = False
    parts: tuple[_Item, ...] = ()

    @property
    def locked(self) -> bool:
        return self.hard or self.kept


@dataclass(frozen=True, slots=True)
class _Provenance:
    """The items one summary call replaces, separated from reference-only context.

    Reference items are prior context shown to the summary model; they stay in
    the history, so they never contribute ancestry, sources, generation,
    facts or protected text. A call whose items are all references condenses
    context for a later call and replaces nothing.
    """

    items: tuple[_Item, ...]
    messages: tuple[Message, ...]
    lineages: tuple[SummaryLineage, ...]
    condenses_context: bool

    @classmethod
    def of(cls, items: Sequence[_Item]) -> _Provenance:
        condenses_context = all(item.reference for item in items)
        sources = tuple(items if condenses_context else (i for i in items if not i.reference))
        messages = tuple(message for item in sources for message in item.messages)
        lineages = dict.fromkeys(
            message.lineage for message in messages if message.lineage is not None
        )
        return cls(sources, messages, tuple(lineages), condenses_context)

    @property
    def generation(self) -> int:
        return max((lineage.generation for lineage in self.lineages), default=0) + 1

    @property
    def summary_ids(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(lineage.summary_id for lineage in self.lineages if lineage.summary_id)
        )

    def ranges(self) -> tuple[SourceRange, ...]:
        ranges: dict[int, list[SourceRange]] = {}
        for item in self.items:
            for source in item.sources:
                ranges.setdefault(source.message_index, []).append(source)
        merged: list[SourceRange] = []
        for index, spans in sorted(ranges.items()):
            for span in sorted(set(spans), key=lambda source: (source.start, source.end)):
                if merged and merged[-1].message_index == index and span.start <= merged[-1].end:
                    previous = merged[-1]
                    merged[-1] = SourceRange(index, previous.start, max(previous.end, span.end))
                else:
                    merged.append(span)
        return tuple(merged)

    def message_ids(self, history: Sequence[Message]) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                message.id
                for item in self.items
                for message in (
                    item.messages
                    if item.generated
                    else tuple(history[source.message_index] for source in item.sources)
                )
                if message.id
            )
        )


class _NoProgressError(ReductionError):
    """A model response did not make an oversized internal request smaller."""


class ReductionRunner:
    """Apply one strategy while enforcing request and final-history budgets."""

    def __init__(
        self,
        *,
        messages: Sequence[Message],
        units: Sequence[Unit],
        facts: Sequence[Fact],
        protected_texts: Sequence[str],
        model: LanguageModel,
        target_counter: TokenCounter,
        summary_counter: TokenCounter,
        target_budget: ModelBudget,
        summary_budget: ModelBudget,
        strategy: ReductionStrategy,
        prompt: str,
        keep_from: int,
        adaptive_keep: bool,
        max_chunk_tokens: int | None,
        max_model_calls: int,
        max_concurrency: int,
        model_slots: asyncio.Semaphore,
        propagate_errors: tuple[type[BaseException], ...],
    ) -> None:
        self.messages = tuple(messages)
        self.units = tuple(units)
        self.facts = tuple(facts)
        self.protected_texts = tuple(dict.fromkeys(protected_texts))
        self.model = model
        self.target_counter = target_counter
        self.summary_counter = summary_counter
        self.target_budget = target_budget
        self._summary_budget = summary_budget
        self.strategy = strategy
        self.prompt = prompt
        self.keep_from = keep_from
        self.adaptive_keep = adaptive_keep
        self.max_chunk_tokens = max_chunk_tokens
        self.max_model_calls = max_model_calls
        self.max_concurrency = max_concurrency
        self._model_slots = model_slots
        self.propagate_errors = propagate_errors
        self.records: list[ReductionRecord] = []
        self.model_calls = 0
        self.max_request_tokens = 0
        self._chunk_limit = 0
        self._restated = False

    async def run(self, *, force: bool) -> ReductionResult:
        """Return a verified history, or raise without discarding input."""
        if orphaned_tool_results(self.messages):
            raise ReductionError("the input contains a tool result without its call")
        self._tool_blocks()
        original = [
            _Item(
                (message,),
                (SourceRange(index, 0, len(message.content)),),
                message.group_id,
                source_index=index,
                end=len(message.content),
            )
            for index, message in enumerate(self.messages)
        ]
        candidate, size, restated = await self._candidate(original)
        if size <= self.target_budget.available_tokens and not force:
            return ReductionResult(tuple(candidate), (), 0, 0, 0, 0, restated)
        empty = self._render((), self._summary_budget.limit)
        empty_tokens = await self.summary_counter.count([Message("user", empty)])
        room = self._summary_budget.available_tokens - empty_tokens
        if room <= 0:
            raise ConfigurationError(
                "the summary prompt leaves no room in the summary model budget"
            )
        default_chunk_limit = max(1, room // 2)
        self._chunk_limit = min(self.max_chunk_tokens or default_chunk_limit, default_chunk_limit)
        assignments = await self._assignments()
        items = await self._items(assignments)
        if type(self.strategy) is SequentialReduction:
            items = await self._pack_sequential(items)
        initial_chunks = sum(not item.hard for item in items)
        passes = 0
        called = False
        while True:
            candidate, size, restated = await self._candidate(items)
            if size <= self.target_budget.available_tokens and (
                not force or (called and await self._forced_complete(items))
            ):
                return ReductionResult(
                    tuple(candidate),
                    tuple(self.records),
                    self.model_calls,
                    passes,
                    initial_chunks,
                    self.max_request_tokens,
                    restated or self._restated,
                )
            if size > self.target_budget.available_tokens and self.adaptive_keep:
                available = sum(not item.locked and not item.generated for item in items)
                if (available == 0 or (not called and available == 1)) and self._unlock(items):
                    continue
            descriptions = await self._descriptions(items)
            plan = await self.strategy.plan(descriptions)
            self._validate_plan(plan, items)
            if not plan.groups:
                if self.adaptive_keep and self._unlock(items):
                    continue
                if size <= self.target_budget.available_tokens:
                    return ReductionResult(
                        tuple(candidate),
                        tuple(self.records),
                        self.model_calls,
                        passes,
                        initial_chunks,
                        self.max_request_tokens,
                        restated,
                    )
                raise ReductionError(
                    "the history cannot fit while the configured content remains unchanged"
                )
            passes += 1
            before = size
            locked = sum(
                [await self.target_counter.count(item.messages) for item in items if item.locked]
            )
            reducible = size - locked
            needed = self.target_budget.available_tokens - locked
            ratio = needed / reducible if needed > 0 and reducible > 0 else 1.0
            proposed: list[_Item] | None = None
            for attempt in range(3):
                target = max(1, self._summary_budget.available_tokens // (4 * (attempt + 1)))
                try:
                    results = await self._execute_plan(plan, items, target, ratio / (attempt + 1))
                except _NoProgressError:
                    continue
                proposed = self._replace(items, plan, results)
                _, after, _ = await self._candidate(proposed)
                if after < before or (after <= self.target_budget.available_tokens and force):
                    items = proposed
                    called = True
                    break
            else:
                if self.adaptive_keep and self._unlock(items):
                    continue
                selected = {index for group in plan.groups for index in group}
                if any(
                    not item.locked and index not in selected for index, item in enumerate(items)
                ):
                    items = [
                        replace(item, hard=True) if index in selected else item
                        for index, item in enumerate(items)
                    ]
                    continue
                raise ReductionError(
                    "the summary model did not reduce the history within the work limit"
                )

    async def _forced_complete(self, items: Sequence[_Item]) -> bool:
        chunks = await self._descriptions(items)
        if any(not chunk.locked and not chunk.is_summary for chunk in chunks):
            return False
        if isinstance(self.strategy, GroupedReduction):
            keys: set[tuple[str | None, int]] = set()
            for chunk in chunks:
                if chunk.locked:
                    continue
                position = chunk.run if self.strategy.config.order == "timeline" else chunk.barrier
                key = (chunk.group_id, position)
                if key in keys:
                    return False
                keys.add(key)
            return True
        return not any(
            not left.locked
            and not right.locked
            and left.run == right.run
            and left.is_summary
            and right.is_summary
            for left, right in pairwise(chunks)
        )

    async def _assignments(self) -> dict[int, list[tuple[int, int, str | None]]]:
        assignments: Sequence[GroupAssignment] = ()
        if isinstance(self.strategy, GroupedReduction):
            assignments = await self.strategy.config.grouping.assign(self.messages)
            if isinstance(assignments, (str, bytes)) or not isinstance(assignments, Sequence):
                raise ConfigurationError(
                    "grouping must return a sequence of GroupAssignment objects"
                )
            if not assignments:
                raise ConfigurationError("grouped reduction requires explicit group assignments")
        by_message: dict[int, list[tuple[int, int, str | None]]] = {}
        for assignment in assignments:
            if not isinstance(assignment, GroupAssignment):
                raise ConfigurationError("grouping must return GroupAssignment objects")
            index, start = assignment.message_index, assignment.start
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or index < 0
                or index >= len(self.messages)
                or isinstance(start, bool)
                or not isinstance(start, int)
                or start < 0
                or not isinstance(assignment.group_id, str)
                or not assignment.group_id.strip()
            ):
                raise ConfigurationError("a group assignment is invalid")
            length = len(self.messages[index].content)
            end = length if assignment.end is None else assignment.end
            if (
                isinstance(end, bool)
                or not isinstance(end, int)
                or end > length
                or end < start
                or (end == start and length != 0)
            ):
                raise ConfigurationError("a group assignment is outside its message")
            by_message.setdefault(index, []).append((start, end, assignment.group_id))
        result: dict[int, list[tuple[int, int, str | None]]] = {}
        if isinstance(self.strategy, GroupedReduction):
            assigned = {assignment.group_id for assignment in assignments}
            requested = set(self.strategy.config.dependencies)
            requested.update(
                group for groups in self.strategy.config.dependencies.values() for group in groups
            )
            if not requested.issubset(assigned):
                raise ConfigurationError("group dependencies refer to unassigned groups")
        for index, message in enumerate(self.messages):
            spans = sorted(by_message.get(index, ()), key=lambda span: (span[0], span[1]))
            position = 0
            complete: list[tuple[int, int, str | None]] = []
            for start, end, group in spans:
                if start < position or (complete and start == end):
                    raise ConfigurationError("group assignments must not overlap")
                if start > position:
                    complete.append((position, start, None))
                complete.append((start, end, group))
                position = end
            if position < len(message.content) or not complete:
                complete.append((position, len(message.content), None))
            result[index] = complete
        return result

    def _tool_blocks(self) -> tuple[dict[int, int], set[int]]:
        requested: dict[str, int] = {}
        answered: set[str] = set()
        intervals: list[tuple[int, int]] = []
        for index, message in enumerate(self.messages):
            for call in message.tool_calls:
                if not call.id or call.id in requested:
                    raise ReductionError("tool calls must have unique, nonempty identifiers")
                requested[call.id] = index
            if message.role == "tool":
                call_id = message.tool_call_id or ""
                if call_id not in requested or call_id in answered:
                    raise ReductionError("a tool result has no unique preceding tool call")
                answered.add(call_id)
                intervals.append((requested[call_id], index))
        merged: list[tuple[int, int]] = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        pending = {index for call_id, index in requested.items() if call_id not in answered}
        return dict(merged), pending

    async def _items(
        self, assignments: dict[int, list[tuple[int, int, str | None]]]
    ) -> list[_Item]:
        blocks, pending = self._tool_blocks()
        boundaries: dict[int, list[int]] = {}
        unit_text: dict[int, list[str]] = {}
        for unit in self.units:
            unit_text.setdefault(unit.message_index, []).append(unit.text)
        for index, texts in unit_text.items():
            if index < len(self.messages) and "".join(texts) == self.messages[index].content:
                position = 0
                points: list[int] = []
                for text in texts:
                    position += len(text)
                    points.append(position)
                boundaries[index] = points
        items: list[_Item] = []
        index = 0
        while index < len(self.messages):
            if index in blocks:
                end = blocks[index]
                group_ids: set[str] = set()
                for source in range(index, end + 1):
                    for start, stop, group in assignments[source]:
                        if group is not None:
                            if start != 0 or stop != len(self.messages[source].content):
                                raise ConfigurationError(
                                    "a tool exchange cannot be split into groups"
                                )
                            group_ids.add(group)
                if len(group_ids) > 1:
                    raise ConfigurationError("a tool exchange cannot belong to conflicting groups")
                messages = self.messages[index : end + 1]
                hard = any(
                    message.role == "system" or not message.rewritable for message in messages
                ) or any(source in pending for source in range(index, end + 1))
                items.append(
                    _Item(
                        messages,
                        tuple(
                            SourceRange(source, 0, len(self.messages[source].content))
                            for source in range(index, end + 1)
                        ),
                        next(iter(group_ids), None),
                        hard=hard,
                        kept=end >= self.keep_from,
                    )
                )
                index = end + 1
                continue
            message = self.messages[index]
            hard = message.role == "system" or not message.rewritable or index in pending
            if hard:
                items.append(
                    _Item(
                        (message,),
                        (SourceRange(index, 0, len(message.content)),),
                        None,
                        source_index=index,
                        end=len(message.content),
                        hard=True,
                        kept=index >= self.keep_from,
                    )
                )
            else:
                for start, end, group in assignments[index]:
                    points = [point for point in boundaries.get(index, ()) if start < point < end]
                    begin = start
                    for stop in [*points, end]:
                        items.extend(await self._split_message(message, index, begin, stop, group))
                        begin = stop
            index += 1
        return items

    async def _split_message(
        self, message: Message, index: int, start: int, end: int, group: str | None
    ) -> list[_Item]:
        result: list[_Item] = []
        position = start
        while position < end or (start == end and not result):

            async def fits(stop: int, begin: int = position) -> bool:
                fragment = replace(
                    message,
                    content=message.content[begin:stop],
                    group_id=group,
                    protected_spans=(),
                    native=None,
                )
                return await self._fits_chunk(fragment)

            best = position
            high = min(end, position + max(1, self._chunk_limit))
            while await fits(high):
                best = high
                if high == end:
                    break
                high = min(end, position + 2 * (high - position))
            low, high = best + 1, high - 1
            while low <= high:
                middle = (low + high) // 2
                if await fits(middle):
                    best = middle
                    low = middle + 1
                else:
                    high = middle - 1
            if best == position and position < end:
                raise ConfigurationError("the summary budget is too small for one source fragment")
            if best < end and best - position > 32:
                split = max(
                    message.content.rfind("\n", position + (best - position) // 2, best),
                    message.content.rfind(" ", position + (best - position) // 2, best),
                )
                if split >= 0:
                    best = split + 1
            fragment = replace(
                message,
                content=message.content[position:best],
                group_id=group,
                protected_spans=(),
                native=None,
            )
            result.append(
                _Item(
                    (fragment,),
                    (SourceRange(index, position, best),),
                    group,
                    source_index=index,
                    start=position,
                    end=best,
                    kept=index >= self.keep_from,
                )
            )
            position = best
        return result

    async def _fits_chunk(self, message: Message) -> bool:
        text = transcript((message,))
        tokens = await self.summary_counter.count([Message("user", text)])
        return tokens <= self._chunk_limit and await self._fits(
            (message,), self._summary_budget.limit
        )

    async def _pack_sequential(self, items: Sequence[_Item]) -> list[_Item]:
        packed: list[_Item] = []
        start = 0
        while start < len(items):
            if items[start].locked:
                packed.append(items[start])
                start += 1
                continue
            end = start
            while end < len(items) and not items[end].locked:
                end += 1
            while start < end:
                best = start + 1
                high = min(end, start + 2)
                while high > best and await self._fits_chunk_items(items[start:high]):
                    best = high
                    if high == end:
                        break
                    high = min(end, start + 2 * (high - start))
                low, upper = best + 1, high - 1
                while low <= upper:
                    middle = (low + upper) // 2
                    if await self._fits_chunk_items(items[start:middle]):
                        best = middle
                        low = middle + 1
                    else:
                        upper = middle - 1
                parts = tuple(items[start:best])
                if len(parts) == 1:
                    packed.append(parts[0])
                else:
                    packed.append(
                        _Item(
                            tuple(message for part in parts for message in part.messages),
                            tuple(source for part in parts for source in part.sources),
                            parts[0].group_id,
                            parts=parts,
                        )
                    )
                start = best
        return packed

    async def _fits_chunk_items(self, items: Sequence[_Item]) -> bool:
        messages = tuple(message for item in items for message in item.messages)
        text = transcript(messages)
        tokens = await self.summary_counter.count([Message("user", text)])
        return tokens <= self._chunk_limit and await self._fits(
            messages, self._summary_budget.limit
        )

    def _render(
        self, messages: Sequence[Message], target: int, reference: Sequence[Message] = ()
    ) -> str:
        content = transcript(messages)
        if reference:
            content = (
                "<prior_context>\n" + transcript(reference) + "\n</prior_context>\n"
                "Reference is prior context only. Summarize source, preserving dependencies "
                "and corrections.\n"
                "<source>\n" + content + "\n</source>"
            )
        return (
            self.prompt.replace("{messages}", content)
            + f"\n\nKeep the summary within {target} tokens while preserving required details."
        )

    def _request(self, items: Sequence[_Item], target: int) -> str:
        if all(item.reference for item in items):
            return self._render(
                tuple(message for item in items for message in item.messages), target
            )
        return self._render(
            tuple(message for item in items if not item.reference for message in item.messages),
            target,
            tuple(message for item in items if item.reference for message in item.messages),
        )

    async def _fits_items(self, items: Sequence[_Item], target: int) -> bool:
        request = Message("user", self._request(items, target))
        return await self.summary_counter.count([request]) <= self._summary_budget.available_tokens

    async def _fits(self, messages: Sequence[Message], target: int) -> bool:
        request = Message("user", self._render(messages, target))
        return await self.summary_counter.count([request]) <= self._summary_budget.available_tokens

    async def _descriptions(self, items: Sequence[_Item]) -> list[ReductionChunk]:
        chunks: list[ReductionChunk] = []
        barrier = 0
        run = 0
        previous: object = object()
        grouped = isinstance(self.strategy, GroupedReduction)
        for item in items:
            if item.locked:
                barrier += 1
                run += 1
                previous = object()
            elif grouped and item.group_id != previous:
                run += 1
                previous = item.group_id
            elif not grouped:
                run = barrier
            chunks.append(
                ReductionChunk(
                    tokens=await self.target_counter.count(item.messages),
                    sources=item.sources,
                    group_id=item.group_id,
                    run=run,
                    barrier=barrier,
                    is_summary=item.generated,
                    locked=item.locked,
                )
            )
        return chunks

    def _validate_plan(self, plan: ReductionPlan, items: Sequence[_Item]) -> None:
        if not isinstance(plan, ReductionPlan):
            raise ConfigurationError("a reduction strategy must return a ReductionPlan")
        if not isinstance(plan.groups, tuple) or not isinstance(plan.concurrent, bool):
            raise ConfigurationError(
                "a reduction plan must contain tuple groups and a bool concurrency"
            )
        used: set[int] = set()
        for group in plan.groups:
            if not isinstance(group, tuple) or not group:
                raise ConfigurationError("reduction groups must contain ordered unique indexes")
            for index in group:
                if (
                    isinstance(index, bool)
                    or not isinstance(index, int)
                    or not 0 <= index < len(items)
                ):
                    raise ConfigurationError("a reduction plan contains an invalid chunk index")
                if index in used or items[index].locked:
                    raise ConfigurationError("a reduction plan overlaps or rewrites locked content")
                used.add(index)
            if tuple(sorted(group)) != group:
                raise ConfigurationError("reduction groups must contain ordered unique indexes")
            if any(item.locked for item in items[group[0] : group[-1] + 1]):
                raise ConfigurationError("a reduction group cannot cross locked content")
            if not (
                isinstance(self.strategy, GroupedReduction)
                and self.strategy.config.order == "grouped"
            ) and group != tuple(range(group[0], group[-1] + 1)):
                raise ConfigurationError("a reduction group must be contiguous")

    def _unlock(self, items: list[_Item]) -> bool:
        first = next((item for item in items if item.kept and not item.hard), None)
        if first is None:
            return False
        indexes = {source.message_index for source in first.sources}
        for index, item in enumerate(items):
            if (
                item.kept
                and not item.hard
                and any(source.message_index in indexes for source in item.sources)
            ):
                items[index] = replace(item, kept=False)
        return True

    async def _execute_plan(
        self, plan: ReductionPlan, items: Sequence[_Item], target: int, scale: float
    ) -> list[_Item]:
        async def execute(group: tuple[int, ...]) -> _Item:
            async with semaphore:
                context: list[_Item] = []
                if isinstance(self.strategy, GroupedReduction):
                    label = items[group[0]].group_id
                    dependencies = (
                        self.strategy.config.dependencies.get(label, ())
                        if label is not None
                        else ()
                    )
                    related = {label, *dependencies}
                    context = [
                        replace(item, reference=True)
                        for item in items[: group[0]]
                        if item.group_id in related
                    ]
                # Ask for the share of the deficit this group must absorb, not a fixed budget.
                source = [message for index in group for message in items[index].messages]
                goal = max(1, int(await self.summary_counter.count(source) * scale))
                return await self._summarize(
                    [*context, *(items[index] for index in group)], min(target, goal)
                )

        semaphore = asyncio.Semaphore(self.max_concurrency if plan.concurrent else 1)
        if plan.concurrent and self.max_concurrency > 1:
            result: list[_Item] = []
            for start in range(0, len(plan.groups), self.max_concurrency):
                tasks = [
                    asyncio.create_task(execute(group))
                    for group in plan.groups[start : start + self.max_concurrency]
                ]
                try:
                    result.extend(await asyncio.gather(*tasks))
                except BaseException:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    raise
            return result
        return [await execute(group) for group in plan.groups]

    @staticmethod
    def _replace(
        items: Sequence[_Item], plan: ReductionPlan, results: Sequence[_Item]
    ) -> list[_Item]:
        first = {group[0]: result for group, result in zip(plan.groups, results, strict=True)}
        consumed = {index for group in plan.groups for index in group}
        result: list[_Item] = []
        for index, item in enumerate(items):
            if index in first:
                result.append(first[index])
            elif index not in consumed:
                result.append(item)
        return result

    async def _summarize(self, items: Sequence[_Item], target: int) -> _Item:
        current = list(items)
        while True:
            expanded: list[_Item] = []
            for item in current:
                if await self._fits_items((item,), target):
                    expanded.append(item)
                else:
                    expanded.extend(await self._expand(item))
            current = expanded
            if await self._fits_items(current, target):
                return await self._call(current, target)
            batches: list[list[_Item]] = []
            for item in current:
                if not batches:
                    batches.append([item])
                    continue
                proposed = [*batches[-1], item]
                if await self._fits_items(proposed, target):
                    batches[-1].append(item)
                else:
                    batches.append([item])
            before = sum([await self.summary_counter.count(item.messages) for item in current])
            current = [await self._call(batch, target) for batch in batches]
            after = sum([await self.summary_counter.count(item.messages) for item in current])
            if after >= before and not await self._fits_items(current, target):
                raise _NoProgressError("the summary model did not reduce an oversized request")

    async def _expand(self, item: _Item) -> list[_Item]:
        if item.parts:
            return list(item.parts)
        expanded: list[_Item] = []
        for index, message in enumerate(item.messages):
            source = (
                item.sources[index]
                if not item.generated and len(item.messages) == len(item.sources)
                else None
            )
            source_index = source.message_index if source is not None else 0
            if message.tool_calls and await self._fits_items(
                (replace(item, messages=(message,)),), self._summary_budget.limit
            ):
                expanded.append(
                    replace(
                        item,
                        messages=(message,),
                        sources=(source,) if source is not None else item.sources,
                        source_index=None,
                        kept=False,
                    )
                )
                continue
            content = replace(message, tool_calls=()) if message.tool_calls else message
            parts = await self._split_message(
                content, source_index, 0, len(content.content), item.group_id
            )
            for part in parts:
                if item.generated:
                    sources = item.sources
                elif source is not None:
                    sources = (
                        SourceRange(
                            source.message_index, source.start + part.start, source.start + part.end
                        ),
                    )
                else:
                    sources = ()
                expanded.append(
                    replace(
                        part,
                        sources=sources,
                        source_index=None,
                        generated=item.generated,
                        kept=False,
                        reference=item.reference,
                    )
                )
            if message.tool_calls:
                metadata = transcript((replace(message, content="", protected_spans=()),))
                synthetic = Message("user", metadata)
                parts = await self._split_message(
                    synthetic, source_index, 0, len(metadata), item.group_id
                )
                sources = (
                    (SourceRange(source.message_index, source.end, source.end),)
                    if source is not None
                    else item.sources
                )
                expanded.extend(
                    replace(
                        part,
                        sources=sources,
                        source_index=None,
                        generated=item.generated,
                        kept=False,
                        reference=item.reference,
                    )
                    for part in parts
                )
        return expanded

    async def _call(self, items: Sequence[_Item], target: int) -> _Item:
        provenance = _Provenance.of(items)
        messages = provenance.messages
        request = self._request(items, target)
        tokens = await self.summary_counter.count([Message("user", request)])
        if tokens > self._summary_budget.available_tokens:
            raise ReductionError("a summary request exceeds the configured model budget")
        if self.model_calls >= self.max_model_calls:
            raise ReductionError("the configured summary model call limit was reached")
        self.model_calls += 1
        self.max_request_tokens = max(self.max_request_tokens, tokens)
        try:
            async with self._model_slots:
                reply = await self.model.complete([ChatMessage("user", request)])
        except self.propagate_errors:
            raise
        except Exception as error:
            raise ReductionError(f"the summary model failed ({type(error).__name__})") from error
        if not isinstance(reply, str) or not reply.strip():
            raise ReductionError("the summary model returned an empty summary")
        summary_id = new_summary_id()
        lineages = provenance.lineages
        missing_from_source = set(validate(messages, self.facts).missing)
        facts = tuple(
            dict.fromkeys(
                [
                    *(fact for fact in self.facts if fact not in missing_from_source),
                    *(fact for lineage in lineages for fact in lineage.facts),
                ]
            )
        )
        protected = tuple(
            dict.fromkeys(
                [
                    *(
                        text
                        for text in self.protected_texts
                        if any(text in m.content for m in messages)
                    ),
                    *(text for lineage in lineages for text in lineage.protected_texts),
                ]
            )
        )
        group_id = provenance.items[0].group_id
        summary = replace(
            stamp(
                summary_message(summary_text(reply)),
                summary_id=summary_id,
                generation=provenance.generation,
                source_summary_ids=provenance.summary_ids,
                facts=facts,
                protected_texts=protected,
            ),
            group_id=group_id,
        )
        restored, restated = self._restore((summary,), facts, protected)
        self._restated |= restated
        summary = restored[0]
        if not provenance.condenses_context:
            self.records.append(ReductionRecord(summary_id, provenance.message_ids(self.messages)))
        return _Item(
            (summary,),
            provenance.ranges(),
            group_id,
            generated=True,
            reference=provenance.condenses_context,
        )

    def _assemble(self, items: Sequence[_Item]) -> list[Message]:
        items = [part for item in items for part in (item.parts or (item,))]
        result: list[Message] = []
        seen: set[int] = set()
        index = 0
        while index < len(items):
            item = items[index]
            if item.source_index is None or item.generated:
                result.extend(item.messages)
                index += 1
                continue
            source_index = item.source_index
            start, end = item.start, item.end
            stop = index + 1
            while (
                stop < len(items)
                and items[stop].source_index == source_index
                and not items[stop].generated
                and items[stop].start == end
            ):
                end = items[stop].end
                stop += 1
            original = self.messages[source_index]
            if start == 0 and end == len(original.content):
                result.append(original)
            else:
                spans = tuple(
                    ProtectedSpan(max(span.start, start) - start, min(span.end, end) - start)
                    for span in original.protected_spans
                    if span.start < end and span.end > start
                )
                result.append(
                    replace(
                        original,
                        content=original.content[start:end],
                        id=original.id if source_index not in seen else None,
                        protected_spans=spans,
                        native=original.native if source_index not in seen else None,
                    )
                )
            seen.add(source_index)
            index = stop
        return result

    async def _candidate(self, items: Sequence[_Item]) -> tuple[list[Message], int, bool]:
        messages, restated = self._restore(self._assemble(items), self.facts, self.protected_texts)
        if self.protected_texts:
            for index, message in enumerate(messages):
                if message.lineage is None or not message.rewritable:
                    continue
                carried = tuple(
                    dict.fromkeys((*message.lineage.protected_texts, *self.protected_texts))
                )
                messages[index] = replace(
                    message, lineage=replace(message.lineage, protected_texts=carried)
                )
                break
            else:
                for text in self.protected_texts:
                    for index, message in enumerate(messages):
                        start = message.content.find(text)
                        if start >= 0:
                            span = ProtectedSpan(start, start + len(text))
                            if span not in message.protected_spans:
                                messages[index] = replace(
                                    message,
                                    protected_spans=(*message.protected_spans, span),
                                )
                            break
                    else:
                        raise ReductionError("required exact text cannot be carried forward")
        return messages, await self.target_counter.count(messages), restated

    def _restore(
        self, messages: Sequence[Message], facts: Sequence[Fact], protected: Sequence[str]
    ) -> tuple[list[Message], bool]:
        messages = list(messages)
        checked = validate(messages, facts)
        if checked.orphaned_tool_results:
            raise ReductionError("reduction would separate a tool result from its call")
        restated = bool(checked.missing)
        if checked.missing:
            messages = restate(messages, checked.missing)
        missing = tuple(
            text for text in protected if not any(text in message.content for message in messages)
        )
        if missing:
            restated = True
            block = "Exact required text:\n" + "\n".join(f"- {text}" for text in missing)
            for index, message in enumerate(messages):
                if message.is_summary and message.rewritable:
                    messages[index] = message.with_content(f"{message.content}\n\n{block}")
                    break
            else:
                raise ReductionError("required exact text cannot be restored without a summary")
        return messages, restated
