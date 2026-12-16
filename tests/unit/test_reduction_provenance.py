"""Reference-only context must reach the summary model without entering provenance."""

from __future__ import annotations

from dataclasses import replace

from contextsage import (
    Fact,
    GroupedReduction,
    GroupedReductionConfig,
    Message,
    SourceRange,
    SummaryLineage,
)
from contextsage._pipeline.reduction import ReductionRecord, ReductionRunner, _Item
from tests.support.builders import FakeModel
from tests.unit.test_reduction import runner

DEPENDENCY_FACT = Fact("Dependency ticket is DEP-9", ("DEP-9",))


def item(messages: list[Message], index: int, *, reference: bool = False) -> _Item:
    message = messages[index]
    return _Item(
        (message,),
        (SourceRange(index, 0, len(message.content)),),
        message.group_id,
        source_index=index,
        end=len(message.content),
        reference=reference,
    )


def summary(
    summary_id: str,
    text: str,
    *,
    generation: int,
    group: str,
    sources: tuple[str, ...] = (),
    facts: tuple[Fact, ...] = (),
    protected: tuple[str, ...] = (),
) -> Message:
    return Message(
        "user",
        text,
        id=summary_id,
        group_id=group,
        lineage=SummaryLineage(
            summary_id,
            generation=generation,
            source_summary_ids=sources,
            facts=facts,
            protected_texts=protected,
        ),
    )


def work(messages: list[Message], model: FakeModel | None = None) -> ReductionRunner:
    return runner(messages, summary=5000, model=model, protected=("PIN-DEP",))


def lineage(result: _Item) -> SummaryLineage:
    value = result.messages[0].lineage
    assert value is not None
    return value


async def test_plain_sources_produce_a_first_generation_summary():
    messages = [Message("user", "one", id="m0"), Message("user", "two", id="m1")]
    runner_ = work(messages)
    result = await runner_._call([item(messages, 0), item(messages, 1)], 100)
    assert lineage(result).generation == 1
    assert lineage(result).source_summary_ids == ()
    assert result.sources == (SourceRange(0, 0, 3), SourceRange(1, 0, 3))
    assert runner_.records == [ReductionRecord(lineage(result).summary_id, ("m0", "m1"))]


async def test_original_dependency_is_prompt_context_only():
    model = FakeModel("S")
    messages = [
        Message("user", "DEPENDENCY original", id="dep", group_id="A"),
        Message("user", "SOURCE text", id="src", group_id="B"),
    ]
    runner_ = work(messages, model)
    result = await runner_._call([item(messages, 0, reference=True), item(messages, 1)], 100)
    request = model.requests[0][0].content
    assert "<prior_context>" in request
    assert "DEPENDENCY original" in request.split("</prior_context>")[0]
    assert "SOURCE text" in request.split("<source>")[1]
    assert result.sources == (SourceRange(1, 0, 11),)
    assert result.group_id == "B"
    assert not result.reference
    assert runner_.records == [ReductionRecord(lineage(result).summary_id, ("src",))]


async def test_summarized_dependency_contributes_no_ancestry_generation_or_carried_state():
    messages = [
        summary(
            "dep-summary",
            "DEP-9 and PIN-DEP were decided",
            generation=4,
            group="A",
            sources=("older",),
            facts=(DEPENDENCY_FACT,),
            protected=("PIN-DEP",),
        ),
        Message("user", "source work", id="src", group_id="B"),
    ]
    runner_ = work(messages)
    runner_.facts = (DEPENDENCY_FACT,)
    result = await runner_._call([item(messages, 0, reference=True), item(messages, 1)], 100)
    value = lineage(result)
    assert value.generation == 1
    assert value.source_summary_ids == ()
    assert value.facts == ()
    assert value.protected_texts == ()
    assert "DEP-9" not in result.messages[0].content
    assert runner_.records == [ReductionRecord(value.summary_id, ("src",))]


async def test_mixed_group_uses_only_its_own_sources():
    messages = [
        summary("dep-summary", "dependency", generation=5, group="A", sources=("a-root",)),
        summary("previous", "earlier B work", generation=2, group="B", sources=("b-root",)),
        Message("user", "new B work", id="b2", group_id="B"),
    ]
    runner_ = work(messages)
    result = await runner_._call(
        [item(messages, 0, reference=True), item(messages, 1), item(messages, 2)], 100
    )
    value = lineage(result)
    assert value.generation == 3
    assert value.source_summary_ids == ("previous",)
    assert result.sources == (SourceRange(1, 0, 14), SourceRange(2, 0, 10))
    assert runner_.records == [ReductionRecord(value.summary_id, ("previous", "b2"))]


async def test_facts_and_protected_text_come_only_from_source_ancestry():
    source_fact = Fact("Source ticket is SRC-1", ("SRC-1",))
    messages = [
        summary(
            "dep-summary",
            "DEP-9 decided",
            generation=4,
            group="A",
            sources=("older",),
            facts=(DEPENDENCY_FACT,),
        ),
        summary(
            "previous",
            "SRC-1 and PIN-DEP kept",
            generation=2,
            group="B",
            sources=("b-root",),
            facts=(source_fact,),
            protected=("PIN-DEP",),
        ),
        Message("user", "more B work", id="b2", group_id="B"),
    ]
    runner_ = work(messages, FakeModel("SRC-1 and PIN-DEP kept, more B work."))
    runner_.facts = (DEPENDENCY_FACT, source_fact)
    result = await runner_._call(
        [item(messages, 0, reference=True), item(messages, 1), item(messages, 2)], 100
    )
    value = lineage(result)
    assert value.facts == (source_fact,)
    assert value.protected_texts == ("PIN-DEP",)
    assert value.generation == 3
    assert runner_.records == [ReductionRecord(value.summary_id, ("previous", "b2"))]


async def test_overlapping_ancestry_is_recorded_once():
    shared = summary("shared", "shared part one part two", generation=2, group="B")
    messages = [
        summary("dep", "dependency of shared", generation=3, group="A", sources=("shared",)),
        shared,
    ]
    first = replace(shared, content="shared part one")
    second = replace(shared, content=" part two")
    runner_ = work(messages)
    parts = [
        _Item((first,), (SourceRange(1, 0, 15),), "B", generated=True),
        _Item((second,), (SourceRange(1, 15, 24),), "B", generated=True),
    ]
    result = await runner_._call([item(messages, 0, reference=True), *parts], 100)
    value = lineage(result)
    assert value.generation == 3
    assert value.source_summary_ids == ("shared",)
    assert result.sources == (SourceRange(1, 0, 24),)
    assert runner_.records == [ReductionRecord(value.summary_id, ("shared",))]


async def test_condensing_reference_context_replaces_nothing():
    model = FakeModel("S")
    messages = [Message("user", "DEPENDENCY " + "x" * 20, id="dep", group_id="A")]
    runner_ = work(messages, model)
    result = await runner_._call([item(messages, 0, reference=True)], 100)
    assert result.reference
    assert "<prior_context>" not in model.requests[0][0].content
    assert "DEPENDENCY" in model.requests[0][0].content
    assert runner_.records == []


def descendants(records: tuple[ReductionRecord, ...], summary_id: str) -> set[str]:
    links = {record.summary_id: record.source_ids for record in records}
    found: set[str] = set()
    pending = [summary_id]
    while pending:
        for source in links.get(pending.pop(), ()):
            if source not in found:
                found.add(source)
                pending.append(source)
    return found


async def test_repeated_grouped_reduction_never_attributes_dependencies():
    model = FakeModel("S")
    messages = [
        *(
            Message("user", f"A{index} " + "a" * 300, id=f"a{index}", group_id="A")
            for index in range(3)
        ),
        *(
            Message("user", f"B{index} " + "b" * 300, id=f"b{index}", group_id="B")
            for index in range(3)
        ),
    ]
    strategy = GroupedReduction(GroupedReductionConfig(dependencies={"B": ("A",)}))
    first = await runner(messages, target=200, summary=900, strategy=strategy, model=model).run(
        force=False
    )
    contents = [request[0].content for request in model.requests]
    assert any("<prior_context>" in content for content in contents)
    # A0 reaches the model as A's source and again as reference context for B.
    assert sum("A0 " in content for content in contents) >= 2
    again = [*first.messages, Message("user", "B3 " + "b" * 300, id="b3", group_id="B")]
    second = await runner(again, target=150, summary=900, strategy=strategy, model=model).run(
        force=True
    )
    groups: dict[str, set[str]] = {"A": set(), "B": set()}
    for result, history in ((first, messages), (second, again)):
        known = {item.id for item in history if item.id is not None}
        for message in result.messages:
            if message.lineage is None or message.group_id is None:
                continue
            leaves = descendants(result.records, message.lineage.summary_id)
            originals = leaves & known
            groups[message.group_id] |= originals
            assert all(
                other.group_id == message.group_id
                for other in history
                if other.id in originals and other.group_id is not None
            )
    assert groups["A"]
    assert groups["B"]
    assert groups["A"].isdisjoint(groups["B"])
    final_b = next(
        message for message in second.messages if message.group_id == "B" and message.lineage
    )
    assert final_b.lineage is not None
    assert final_b.lineage.generation >= 2
    first_a = {message.id for message in first.messages if message.group_id == "A"}
    assert first_a.isdisjoint(final_b.lineage.source_summary_ids)
