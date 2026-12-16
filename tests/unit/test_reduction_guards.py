from __future__ import annotations

import asyncio
from dataclasses import replace
from itertools import pairwise
from typing import TYPE_CHECKING, Any, override

import pytest

from contextsage import (
    AnalysisConfig,
    BudgetConfig,
    ConfigurationError,
    ContextSageConfig,
    ContextSummarizer,
    Fact,
    GroupAssignment,
    GroupedReduction,
    GroupedReductionConfig,
    GroupingPolicy,
    HierarchicalReduction,
    Message,
    ModelBudget,
    ParsingOptions,
    ProtectedSpan,
    ReductionChunk,
    ReductionConfig,
    ReductionError,
    ReductionPlan,
    ReductionStrategy,
    SequentialReduction,
    SourceRange,
    SummarizationRequest,
    SummaryLineage,
    TokenizerTokenCounter,
    ToolCall,
)
from contextsage._pipeline.reduction import _Item
from tests.support.builders import FakeModel, units
from tests.unit.test_reduction import Characters, history, runner

if TYPE_CHECKING:
    from collections.abc import Sequence

    from parsefabric import ChatMessage


class FixedPlan(ReductionStrategy):
    def __init__(self, value: Any) -> None:
        self.value = value

    @override
    async def plan(self, chunks: Sequence[ReductionChunk]) -> ReductionPlan:
        return self.value


class Assignments(GroupingPolicy):
    def __init__(self, value: Any) -> None:
        self.value = value

    @override
    async def assign(self, messages: Sequence[Message]) -> Sequence[GroupAssignment]:
        return self.value


class LineageAwareCharacters(Characters):
    @override
    async def count(self, messages: Sequence[Message]) -> int:
        return await super().count(messages) + sum(
            len(text)
            for message in messages
            if message.lineage is not None
            for text in message.lineage.protected_texts
        )


class ParallelModel(FakeModel):
    def __init__(self, *, fail: bool = False, block: bool = False) -> None:
        super().__init__("S")
        self.fail = fail
        self.block = block
        self.running = 0
        self.peak = 0
        self.cancelled = 0
        self.both_started = asyncio.Event()
        self.release = asyncio.Event()

    @override
    async def complete(self, messages: Sequence[ChatMessage]) -> str:
        self.requests.append(messages)
        self.running += 1
        self.peak = max(self.peak, self.running)
        ordinal = len(self.requests)
        if self.running == 2:
            self.both_started.set()
        try:
            await self.both_started.wait()
            if self.fail:
                if ordinal == 1:
                    raise RuntimeError("unavailable")
                await self.release.wait()
            if self.block:
                await self.release.wait()
            await asyncio.sleep(0.01)
            return self.text
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        finally:
            self.running -= 1


@pytest.mark.parametrize(
    "value",
    [
        None,
        ReductionPlan([], False),  # type: ignore[arg-type]
        ReductionPlan((), 1),  # type: ignore[arg-type]
        ReductionPlan(((),)),
        ReductionPlan(([0],)),  # type: ignore[arg-type]
        ReductionPlan(((False,),)),
        ReductionPlan((("0",),)),  # type: ignore[arg-type]
        ReductionPlan(((-1,),)),
        ReductionPlan(((100,),)),
        ReductionPlan(((0, 0),)),
        ReductionPlan(((1, 0),)),
        ReductionPlan(((0,), (0,))),
        ReductionPlan(((0, 2),)),
    ],
)
async def test_custom_plans_are_validated(value):
    with pytest.raises(ConfigurationError):
        await runner(history(), strategy=FixedPlan(value)).run(force=False)


async def test_custom_plan_cannot_cross_or_rewrite_a_locked_anchor():
    messages = [*history(2), Message("system", "fixed"), *history(2)]
    with pytest.raises(ConfigurationError, match="cross locked"):
        await runner(
            messages,
            target=50,
            strategy=FixedPlan(ReductionPlan(((0, 3),))),
        ).run(force=False)
    with pytest.raises(ConfigurationError, match="locked"):
        await runner(messages, target=50, strategy=FixedPlan(ReductionPlan(((2,),)))).run(
            force=False
        )


@pytest.mark.parametrize(
    "value",
    [
        None,
        "A",
        [object()],
        [GroupAssignment(True, "A")],
        [GroupAssignment(-1, "A")],
        [GroupAssignment(100, "A")],
        [GroupAssignment(0, "")],
        [GroupAssignment(0, "A", -1)],
        [GroupAssignment(0, "A", True)],
        [GroupAssignment(0, "A", end=True)],
        [GroupAssignment(0, "A", end=1000)],
        [GroupAssignment(0, "A", 10, 5)],
        [GroupAssignment(0, "A", 0, 0)],
    ],
)
async def test_group_assignment_errors_are_actionable(value):
    with pytest.raises(ConfigurationError):
        await runner(
            history(),
            strategy=GroupedReduction(GroupedReductionConfig(grouping=Assignments(value))),
        ).run(force=False)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"grouping": object()},
        {"inner": object()},
        {"order": "random"},
        {"dependencies": []},
        {"dependencies": {"": ["A"]}},
        {"dependencies": {"A": "B"}},
        {"dependencies": {"A": [1]}},
    ],
)
def test_grouped_configuration_is_validated(kwargs):
    with pytest.raises(ConfigurationError):
        GroupedReductionConfig(**kwargs)


async def test_dependencies_must_name_assigned_groups():
    with pytest.raises(ConfigurationError, match="unassigned"):
        await runner(
            [Message("user", "x" * 1000, group_id="A")],
            strategy=GroupedReduction(GroupedReductionConfig(dependencies={"A": ("unknown",)})),
        ).run(force=False)


async def test_grouped_carries_prior_context_without_sending_future_context():
    model = FakeModel("S")
    messages = [
        Message("user", "EARLY " + "x" * 400, group_id="A"),
        Message("user", "MIDDLE " + "y" * 400, group_id="B"),
        Message("user", "FUTURE " + "z" * 400, group_id="A"),
    ]
    strategy = GroupedReduction(GroupedReductionConfig(dependencies={"B": ("A",)}))
    await runner(messages, target=150, summary=1500, strategy=strategy, model=model).run(
        force=False
    )
    assert "FUTURE" not in model.requests[0][0].content
    assert any("<prior_context>" in request[0].content for request in model.requests)
    middle = next(
        request[0].content for request in model.requests if "MIDDLE" in request[0].content
    )
    assert "EARLY" in middle
    assert "FUTURE" not in middle


async def test_range_assignments_preserve_unassigned_content_and_empty_messages():
    messages = [Message("user", "A" * 100 + "B" * 100 + "C" * 100), Message("user", "")]
    grouping = Assignments([GroupAssignment(0, "A", 100, 200), GroupAssignment(1, "B")])
    work = runner(
        messages, strategy=GroupedReduction(GroupedReductionConfig(grouping=grouping)), target=150
    )
    assigned = await work._assignments()
    assert assigned[0] == [(0, 100, None), (100, 200, "A"), (200, 300, None)]
    work._chunk_limit = 160
    items = await work._items(assigned)
    assert (
        "".join(message.content for item in items for message in item.messages)
        == messages[0].content
    )
    assert work._assemble(items) == messages
    duplicate = Assignments([GroupAssignment(1, "B"), GroupAssignment(1, "B")])
    with pytest.raises(ConfigurationError, match="overlap"):
        await runner(
            messages,
            strategy=GroupedReduction(GroupedReductionConfig(grouping=duplicate)),
            target=150,
        )._assignments()


async def test_hierarchical_parallelism_is_bounded_and_failures_cancel_siblings():
    model = ParallelModel()
    await runner(history(6), model=model, strategy=HierarchicalReduction(), target=250).run(
        force=False
    )
    assert model.peak == 2
    assert model.running == 0
    failing = ParallelModel(fail=True)
    with pytest.raises(ReductionError, match="model failed"):
        await runner(history(6), model=failing, strategy=HierarchicalReduction()).run(force=False)
    assert failing.cancelled == 1
    assert failing.running == 0


async def test_cancelling_a_parallel_reduction_waits_for_its_model_calls():
    model = ParallelModel(block=True)
    task = asyncio.create_task(
        runner(history(6), model=model, strategy=HierarchicalReduction()).run(force=False)
    )
    await model.both_started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert model.running == 0
    assert model.cancelled == 2


async def test_original_protections_are_present_in_subsequent_folding_requests():
    messages = history()
    messages[0] = Message("user", "PIN=007 " + "x" * 92)
    model = FakeModel("S")
    work = runner(messages, model=model, protected=("PIN=007",))
    work.facts = (Fact("PIN=007", ("PIN=007",)),)
    result = await work.run(force=False)
    assert len(model.requests) > 1
    assert all("PIN=007" in request[0].content for request in model.requests)
    assert any("PIN=007" in message.content for message in result.messages)


async def test_exact_requirements_in_an_untouched_suffix_survive_later_reductions():
    original = history()
    exact = "private wording with exact case"
    original[-1] = Message("user", f"{exact} " + "x" * 70, id="suffix")
    async with ContextSummarizer(
        ContextSageConfig(
            model=FakeModel("S"),
            budget=BudgetConfig(
                target=ModelBudget(500),
                summary=ModelBudget(500),
                target_counter=Characters(),
                summary_counter=Characters(),
            ),
            reduction=ReductionConfig(summary_prompt="Summarize: {messages}"),
            analysis=AnalysisConfig(parsing=ParsingOptions(code_detector=None)),
        )
    ) as engine:
        first = await engine.summarize(
            SummarizationRequest(messages=original, protected_texts=(exact,))
        )
        assert first.event is not None
        assert first.messages[-1] is original[-1]
        assert any(
            message.lineage is not None and exact in message.lineage.protected_texts
            for message in first.messages
        )
        more = [replace(message, id=f"next-{message.id}") for message in history()]
        second = await engine.summarize(SummarizationRequest(messages=[*first.messages, *more]))
    assert second.event is not None
    assert any(exact in message.content for message in second.messages)


async def test_protection_lineage_is_included_in_the_final_budget():
    original = history()
    exact = "private wording with exact case"
    original[-1] = Message("user", f"{exact} " + "x" * 70)
    counter = LineageAwareCharacters()
    async with ContextSummarizer(
        ContextSageConfig(
            model=FakeModel("S"),
            budget=BudgetConfig(
                target=ModelBudget(450),
                summary=ModelBudget(500),
                target_counter=counter,
                summary_counter=Characters(),
            ),
            reduction=ReductionConfig(summary_prompt="Summarize: {messages}"),
            analysis=AnalysisConfig(parsing=ParsingOptions(code_detector=None)),
        )
    ) as engine:
        result = await engine.summarize(
            SummarizationRequest(messages=original, protected_texts=(exact,))
        )
    assert result.event is not None
    assert await counter.count(result.messages) <= 450
    assert result.event.output_tokens <= 450


async def test_oversized_tool_exchange_fragments_keep_their_own_source_ids():
    messages = [
        Message(
            "assistant",
            "CALL-MARKER",
            id="call",
            tool_calls=(ToolCall("c", "read"),),
        ),
        Message("tool", "RESULT-MARKER " + "x" * 1000, id="result", tool_call_id="c"),
    ]
    work = runner(messages)
    work._chunk_limit = 150
    item = _Item(
        tuple(messages),
        tuple(
            SourceRange(index, 0, len(message.content)) for index, message in enumerate(messages)
        ),
        None,
    )
    parts = await work._expand(item)
    call = next(part for part in parts if "CALL-MARKER" in part.messages[0].content)
    result = next(part for part in parts if "RESULT-MARKER" in part.messages[0].content)
    assert {source.message_index for source in call.sources} == {0}
    assert {source.message_index for source in result.sources} == {1}


async def test_oversized_tool_arguments_and_content_are_chunked_without_losing_source_ranges():
    message = Message(
        "assistant",
        "CALL-CONTENT " + "x" * 400,
        id="call",
        tool_calls=(ToolCall("c", "read", {"query": "ARGUMENT-MARKER " + "y" * 1000}),),
    )
    work = runner([message])
    work._chunk_limit = 150
    parts = await work._expand(_Item((message,), (SourceRange(0, 0, len(message.content)),), None))
    ranges = [part.sources[0] for part in parts if part.sources[0].end > part.sources[0].start]
    assert ranges[0].start == 0
    assert ranges[-1].end == len(message.content)
    assert all(left.end == right.start for left, right in pairwise(ranges))
    payload = "".join(part.messages[0].content for part in parts)
    assert "CALL-CONTENT" in payload
    assert "ARGUMENT-MARKER" in payload
    assert all(part.sources[0].message_index == 0 for part in parts)


async def test_a_huge_single_message_has_no_coverage_gaps_and_keeps_a_partial_suffix():
    text = " ".join(f"word-{index:04d}" for index in range(500))
    original = Message(
        "user", text, id="huge", protected_spans=(ProtectedSpan(len(text) - 5, len(text)),)
    )
    work = runner([original], target=700)
    work._chunk_limit = 150
    parts = await work._split_message(original, 0, 0, len(text), None)
    assert "".join(part.messages[0].content for part in parts) == text
    assert all(left.end == right.start for left, right in pairwise(parts))
    assert work._assemble(parts)[0] is original
    result = await work.run(force=False)
    assert await Characters().count(result.messages) <= 700
    assert result.messages[-1].content.endswith(text[-5:])
    assert result.messages[-1].protected_spans


async def test_parsed_unit_boundaries_are_reused_without_losing_text():
    messages = [Message("user", "First paragraph.\n\nSecond paragraph.")]
    work = runner(messages)
    work.units = await units(messages)
    work._chunk_limit = 200
    items = await work._items(await work._assignments())
    assert "".join(item.messages[0].content for item in items) == messages[0].content
    assert work._assemble(items)[0] is messages[0]


async def test_pending_tools_and_opaque_messages_are_never_rewritten():
    messages = [
        *history(5),
        Message("assistant", "", tool_calls=(ToolCall("pending", "read"),)),
        Message("user", "image text", rewritable=False),
    ]
    result = await runner(messages, target=300).run(force=False)
    assert result.messages[-2] is messages[-2]
    assert result.messages[-1] is messages[-1]


@pytest.mark.parametrize(
    "messages",
    [
        [Message("tool", "result", tool_call_id="missing")],
        [Message("assistant", "", tool_calls=(ToolCall("", "read"),))],
        [Message("assistant", "", tool_calls=(ToolCall("c", "read"), ToolCall("c", "read")))],
        [
            Message("assistant", "", tool_calls=(ToolCall("c", "read"),)),
            Message("tool", "x", tool_call_id="c"),
            Message("tool", "x", tool_call_id="c"),
        ],
    ],
)
async def test_invalid_tool_histories_fail_without_partial_results(messages):
    with pytest.raises(ReductionError):
        await runner(messages, target=1).run(force=False)


async def test_grouped_tool_exchanges_reject_conflicts_and_partial_assignments():
    messages = [
        Message("assistant", "call", tool_calls=(ToolCall("c", "read"),), group_id="A"),
        Message("tool", "x" * 1000, tool_call_id="c", group_id="B"),
    ]
    with pytest.raises(ConfigurationError, match="conflicting"):
        await runner(messages, strategy=GroupedReduction()).run(force=False)
    grouping = Assignments([GroupAssignment(1, "A", 0, 10)])
    with pytest.raises(ConfigurationError, match="split"):
        await runner(
            messages, strategy=GroupedReduction(GroupedReductionConfig(grouping=grouping))
        ).run(force=False)


async def test_work_and_request_limits_are_checked_before_model_invocation():
    model = FakeModel("S")
    with pytest.raises(ReductionError, match="call limit"):
        await runner(history(), model=model, target=50, max_calls=1).run(force=False)
    assert len(model.requests) == 1
    work = runner(history())
    with pytest.raises(ReductionError, match="request exceeds"):
        await work._call([_Item((Message("user", "x" * 1000),), (), None)], 100)
    with pytest.raises(ConfigurationError, match="no room"):
        await runner(history(), summary=50).run(force=False)
    with pytest.raises(ConfigurationError, match="fragment"):
        await runner(history(), summary=110).run(force=False)
    with pytest.raises(ConfigurationError, match="summary"):
        BudgetConfig(
            target=ModelBudget(100),
            summary=None,  # type: ignore[arg-type]
            target_counter=Characters(),
            summary_counter=Characters(),
        )


@pytest.mark.parametrize("reply", ["", "   ", None])
async def test_empty_or_invalid_model_outputs_are_explicit_failures(reply):
    with pytest.raises(ReductionError, match="empty summary"):
        await runner(history(), model=FakeModel(reply)).run(force=False)


async def test_expanding_a_generated_summary_retains_ancestry():
    lineage = SummaryLineage("old", protected_texts=("PIN",))
    message = Message("assistant", "PIN " + "x" * 1000, id="old", lineage=lineage)
    work = runner([Message("user", "source", id="original")])
    work._chunk_limit = 150
    parts = await work._expand(_Item((message,), (), None, generated=True))
    assert len(parts) > 1
    assert all(part.messages[0].lineage is lineage for part in parts)
    assert all(part.generated for part in parts)
    assert all(part.source_index is None for part in parts)


async def test_expanding_a_source_free_item_does_not_invent_provenance():
    work = runner([])
    work._chunk_limit = 150
    parts = await work._expand(_Item((Message("user", "x" * 1000),), (), None))
    assert len(parts) > 1
    assert all(not part.sources for part in parts)


async def test_protection_carry_fails_explicitly_if_the_restored_text_is_missing(monkeypatch):
    work = runner([], protected=("required",))
    monkeypatch.setattr(
        work, "_restore", lambda messages, facts, protected: ([Message("user", "missing")], False)
    )
    with pytest.raises(ReductionError, match="cannot be carried"):
        await work._candidate([])


async def test_fact_restoration_cannot_return_an_invalid_tool_history():
    work = runner([])
    with pytest.raises(ReductionError, match="separate"):
        await work._candidate([_Item((Message("tool", "x", tool_call_id="orphan"),), (), None)])
    work.protected_texts = ("absent",)
    with pytest.raises(ReductionError, match="cannot be restored"):
        await work._candidate([_Item((Message("user", "source"),), (), None)])


async def test_forced_reduction_finishes_without_crossing_locked_content():
    work = runner(history(4), target=1000, strategy=GroupedReduction())
    messages = [
        replace(message, group_id="A" if index % 2 else "B")
        for index, message in enumerate(history(4))
    ]
    work.messages = tuple(messages)
    result = await work.run(force=True)
    assert result.model_calls > 0
    assert [message.group_id for message in result.messages] == ["B", "A", "B", "A"]
    grouped = runner(
        messages, target=1000, strategy=GroupedReduction(GroupedReductionConfig(order="grouped"))
    )
    assert len((await grouped.run(force=True)).messages) == 2
    unchanged = runner(history(2), target=1000, keep_from=0)
    assert (await unchanged.run(force=True)).model_calls == 0


@pytest.mark.parametrize(
    "arguments",
    [
        {"adaptive_keep": "yes"},
        {"max_model_calls": None},
        {"protected_texts": "secret"},
        {"protected_texts": [""]},
    ],
)
def test_engine_reduction_configuration_rejects_ambiguous_values(arguments):
    with pytest.raises(ConfigurationError):
        ReductionConfig(**arguments)


def test_engine_requires_an_explicit_target_capacity():
    with pytest.raises(TypeError, match="budget"):
        ContextSageConfig(model=FakeModel())  # type: ignore[call-arg]


async def test_a_valid_distinct_counter_and_same_model_budget_are_supported():
    async with ContextSummarizer(
        ContextSageConfig(
            model=FakeModel(),
            budget=BudgetConfig(
                target=ModelBudget(
                    10000,
                    kind="context",
                    reserved_output_tokens=4000,
                    overhead_tokens=2000,
                    safety_margin=0.10,
                ),
                summary=ModelBudget(
                    10000,
                    kind="context",
                    reserved_output_tokens=4000,
                    overhead_tokens=2000,
                    safety_margin=0.10,
                ),
                target_counter=TokenizerTokenCounter(),
                summary_counter=Characters(),
            ),
        )
    ) as engine:
        assert (await engine.summarize(SummarizationRequest(messages=[]))).event is None


async def test_protected_input_must_exist_even_before_a_trigger_fires():
    async with ContextSummarizer(
        ContextSageConfig(
            model=FakeModel(),
            budget=BudgetConfig(
                target=ModelBudget(1000),
                summary=ModelBudget(1000),
                target_counter=TokenizerTokenCounter(),
                summary_counter=TokenizerTokenCounter(),
            ),
        )
    ) as engine:
        with pytest.raises(ConfigurationError, match="occur"):
            await engine.summarize(
                SummarizationRequest(
                    messages=[Message("user", "source")], protected_texts=("missing",)
                )
            )


async def test_custom_stop_plan_still_honors_the_budget_and_adaptive_keep():
    with pytest.raises(ReductionError, match="unchanged"):
        await runner(
            history(),
            target=100,
            keep_from=3,
            adaptive=True,
            strategy=FixedPlan(ReductionPlan(())),
        ).run(force=False)


async def test_internal_map_work_must_shrink_before_an_oversized_merge():
    work = runner(history(), model=FakeModel("x" * 600))
    items = [_Item((message,), (), None) for message in history(10)]
    with pytest.raises(ReductionError, match="oversized request"):
        await work._summarize(items, 100)
    with pytest.raises(ReductionError, match="did not reduce"):
        await runner(history(), model=FakeModel("x" * 600), keep_from=5, adaptive=True).run(
            force=False
        )


async def test_strategy_terminal_cases_and_forced_completion():
    summary = ReductionChunk(30, (), is_summary=True)
    locked = replace(summary, locked=True)
    assert (await SequentialReduction().plan([summary, summary])).groups == ((0, 1),)
    assert (await SequentialReduction().plan([summary])).groups == ((0,),)
    assert (await HierarchicalReduction().plan([locked, summary])).groups == ((1,),)
    message = Message("assistant", "S", lineage=SummaryLineage("s"))
    item = _Item((message,), (), "A", generated=True)
    work = runner([], strategy=GroupedReduction())
    assert not await work._forced_complete([_Item((Message("user", "original"),), (), None)])
    assert await work._forced_complete([replace(item, hard=True), item])
    assert not await work._forced_complete([item, item])
    work.strategy = SequentialReduction()
    assert not await work._forced_complete([item, item])


@pytest.mark.parametrize(
    "arguments",
    [
        {"group_id": ""},
        {"group_id": 1},
        {"protected_spans": []},
        {"protected_spans": (object(),)},
        {"protected_spans": (ProtectedSpan(0, 100),)},
    ],
)
def test_message_protection_configuration_cannot_be_malformed(arguments):
    with pytest.raises(ValueError, match=r"group_id|protected_spans"):
        Message("user", "source", **arguments)


def test_protected_offsets_cannot_be_modified_by_with_content():
    message = Message("user", "PIN=007", protected_spans=(ProtectedSpan(0, 7),))
    with pytest.raises(ValueError, match="protected"):
        message.with_content("PIN=008")
    assert message.with_content("PIN=007 extra").content == "PIN=007 extra"


async def test_byte_tokenizer_chunk_search_grows_without_slicing_the_whole_input():
    work = runner([])
    work.summary_counter = TokenizerTokenCounter()
    work._chunk_limit = 150
    message = Message("user", "x" * 10000)
    parts = await work._split_message(message, 0, 0, len(message.content), None)
    assert "".join(item.messages[0].content for item in parts) == message.content
    assert len(parts) > 1


async def test_sequential_packing_preserves_anchors_tool_blocks_and_original_messages():
    messages = [
        Message("user", "PIN=007 " + "a" * 30, protected_spans=(ProtectedSpan(0, 7),)),
        Message("assistant", "b" * 30),
        Message("system", "fixed"),
        Message("user", "c" * 30),
        Message("assistant", "", tool_calls=(ToolCall("c", "read"),)),
        Message("tool", "d" * 30, tool_call_id="c"),
        Message("user", "recent"),
    ]
    work = runner(messages, target=50, summary=1_000, keep_from=6)
    work._chunk_limit = 400
    items = await work._items(await work._assignments())
    packed = await work._pack_sequential(items)
    assert len(packed) < len(items)
    assert [item.locked for item in packed] == [False, True, False, True]
    assert all(
        actual is original
        for actual, original in zip(work._assemble(packed), messages, strict=True)
    )
    assert packed[0].parts
    assert await work._expand(packed[0]) == list(packed[0].parts)


async def test_an_oversized_custom_merge_gets_bounded_quality_retries():
    model = FakeModel("x" * 600)
    work = runner(
        history(),
        model=model,
        strategy=FixedPlan(ReductionPlan((tuple(range(10)),))),
    )
    with pytest.raises(ReductionError, match="did not reduce"):
        await work.run(force=False)
    assert 3 <= len(model.requests) <= 100


async def test_grouped_plan_respects_locked_anchors():
    chunk = ReductionChunk(30, (), group_id="A")
    plan = await GroupedReduction().plan([replace(chunk, locked=True), chunk])
    assert plan.groups == ((1,),)


async def test_lone_summaries_are_rewritten_only_when_no_other_work_remains():
    summary_a = ReductionChunk(30, (), group_id="A", run=1, is_summary=True)
    summary_b = replace(summary_a, group_id="B", run=2)
    original_a = replace(summary_a, run=3, is_summary=False)
    grouped = GroupedReduction()
    assert (await grouped.plan([summary_a, summary_b, original_a])).groups == ((2,),)
    assert (await grouped.plan([summary_a, summary_b])).groups == ((0,), (1,))
    summary = ReductionChunk(30, (), is_summary=True)
    hierarchical = HierarchicalReduction()
    assert (await hierarchical.plan([summary, summary, summary])).groups == ((0, 1),)


async def test_requested_summary_size_follows_the_remaining_deficit():
    model = FakeModel("S")
    await runner(history(4), target=200, strategy=HierarchicalReduction(), model=model).run(
        force=False
    )
    assert "within 50 tokens" in model.requests[0][0].content


async def test_actual_overflow_overrides_an_inactive_trigger_and_exact_checks_stay_enabled():
    original = history(6)
    original[0] = Message("user", "PIN=007 " + "x" * 92, protected_spans=(ProtectedSpan(0, 7),))
    async with ContextSummarizer(
        ContextSageConfig(
            model=FakeModel("S"),
            budget=BudgetConfig(
                target=ModelBudget(350),
                summary=ModelBudget(500),
                target_counter=Characters(),
                summary_counter=Characters(),
            ),
            reduction=ReductionConfig(
                summary_prompt="Summarize: {messages}",
                trigger=("tokens", 100000),
                adaptive_keep=True,
            ),
            analysis=AnalysisConfig(parsing=ParsingOptions(code_detector=None)),
        )
    ) as engine:
        result = await engine.summarize(SummarizationRequest(messages=original))
    assert result.event is not None
    assert result.event.output_tokens <= 350
    assert result.event.validation_status in {"passed", "failed_recovered"}
    assert any("PIN=007" in message.content for message in result.messages)
