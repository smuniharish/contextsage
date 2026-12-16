from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, override

import pytest
from parsefabric.execution import AsyncExecutionBackend

from contextsage import (
    AnalysisConfig,
    BudgetConfig,
    ContextSageConfig,
    ContextSummarizer,
    ParsingOptions,
    ReductionConfig,
    SummarizationRequest,
)
from contextsage._pipeline.reduction import ReductionRunner
from contextsage.contracts import TokenCounter
from contextsage.errors import ConfigurationError, ReductionError
from contextsage.messages import Message, ProtectedSpan, ToolCall
from contextsage.reduction import (
    GroupAssignment,
    GroupedReduction,
    GroupedReductionConfig,
    GroupingPolicy,
    HierarchicalReduction,
    ModelBudget,
    ReductionChunk,
    SequentialReduction,
)
from tests.support.builders import FakeModel

if TYPE_CHECKING:
    from collections.abc import Sequence

    from contextsage.reduction import ReductionStrategy


class Characters(TokenCounter):
    @override
    async def count(self, messages: Sequence[Message]) -> int:
        return sum(len(message.content) for message in messages)


def runner(
    messages: Sequence[Message],
    *,
    target: int = 500,
    summary: int = 500,
    strategy: ReductionStrategy | None = None,
    keep_from: int | None = None,
    adaptive: bool = False,
    protected: Sequence[str] = (),
    model: FakeModel | None = None,
    max_calls: int = 100,
) -> ReductionRunner:
    return ReductionRunner(
        messages=messages,
        units=(),
        facts=(),
        protected_texts=protected,
        model=model or FakeModel("S"),
        target_counter=Characters(),
        summary_counter=Characters(),
        target_budget=ModelBudget(target),
        summary_budget=ModelBudget(summary),
        strategy=strategy or SequentialReduction(),
        prompt="Summarize:\n{messages}",
        keep_from=len(messages) if keep_from is None else keep_from,
        adaptive_keep=adaptive,
        max_chunk_tokens=None,
        max_model_calls=max_calls,
        max_concurrency=2,
        model_slots=asyncio.Semaphore(2),
        propagate_errors=(),
    )


def history(count: int = 10) -> list[Message]:
    return [Message("user", f"block-{index} " + "x" * 92, id=f"m{index}") for index in range(count)]


def test_model_budget_distinguishes_input_and_context_limits():
    assert ModelBudget(1000, overhead_tokens=30, safety_margin=0.1).available_tokens == 870
    assert (
        ModelBudget(
            1000, kind="context", reserved_output_tokens=100, overhead_tokens=30
        ).available_tokens
        == 870
    )
    with pytest.raises(ConfigurationError, match="input-only"):
        ModelBudget(1000, reserved_output_tokens=10)


@pytest.mark.parametrize(
    "arguments",
    [
        {"limit": 0},
        {"limit": True},
        {"limit": 1, "overhead_tokens": -1},
        {"limit": 1, "kind": "other"},
        {"limit": 10, "safety_margin": 1.0},
        {"limit": 10, "overhead_tokens": 10},
    ],
)
def test_model_budget_rejects_invalid_values(arguments):
    with pytest.raises(ConfigurationError):
        ModelBudget(**arguments)


async def test_sequential_stops_at_first_fitting_prefix_and_keeps_suffix():
    original = history()
    model = FakeModel("S")
    result = await runner(original, model=model).run(force=False)
    assert await Characters().count(result.messages) <= 500
    assert len(model.requests) > 1
    assert all(len(request[0].content) <= 500 for request in model.requests)
    assert result.messages[0].is_summary
    suffix = result.messages[1:]
    assert suffix
    assert all(
        actual is expected
        for actual, expected in zip(suffix, original[-len(suffix) :], strict=True)
    )
    assert result.model_calls == len(model.requests)
    assert result.max_request_tokens == max(len(request[0].content) for request in model.requests)


async def test_sequential_batches_short_messages_without_losing_the_untouched_suffix():
    original = [
        Message("user", ("PIN=007 " if index == 0 else "") + "detail " * 6, id=f"m{index}")
        for index in range(200)
    ]
    model = FakeModel("S")
    result = await runner(
        original, target=3_000, summary=10_000, model=model, max_calls=5, protected=("PIN=007",)
    ).run(force=False)
    assert result.model_calls <= 5
    assert await Characters().count(result.messages) <= 3_000
    assert any("PIN=007" in message.content for message in result.messages)
    suffix = result.messages[1:]
    assert suffix
    assert all(
        actual is expected
        for actual, expected in zip(suffix, original[-len(suffix) :], strict=True)
    )
    transcript = "\n".join(request[0].content for request in model.requests)
    assert all(f'id="{message.id}"' in transcript for message in original[: -len(suffix)])


async def test_hierarchical_reduces_multiple_levels():
    model = FakeModel("S")
    result = await runner(history(), target=100, strategy=HierarchicalReduction(), model=model).run(
        force=False
    )
    assert await Characters().count(result.messages) <= 100
    assert result.passes > 1
    assert any(
        record.source_ids and record.source_ids[0].startswith("contextsage-summary-")
        for record in result.records
    )
    assert all(len(request[0].content) <= 500 for request in model.requests)


async def test_exact_text_is_restored_even_when_its_source_was_rewritten():
    messages = history()
    messages[0] = Message("user", "KEY=AB " + "x" * 93, protected_spans=(ProtectedSpan(0, 6),))
    result = await runner(messages, protected=("KEY=AB",)).run(force=False)
    assert any("KEY=AB" in message.content for message in result.messages)
    assert result.facts_restated
    assert await Characters().count(result.messages) <= 500


async def test_grouped_default_preserves_interleaved_timeline():
    messages = [
        Message("user", f"{group}{index} " + "x" * 150, group_id=group)
        for index, group in enumerate(("A", "B", "A"))
    ]
    result = await runner(messages, target=120, strategy=GroupedReduction()).run(force=False)
    assert [message.group_id for message in result.messages] == ["A", "B", "A"]
    assert await Characters().count(result.messages) <= 120


async def test_grouped_can_explicitly_consolidate_interleaved_tasks():
    messages = [
        Message("user", f"{group}{index} " + "x" * 150, group_id=group)
        for index, group in enumerate(("A", "B", "A"))
    ]
    result = await runner(
        messages, target=100, strategy=GroupedReduction(GroupedReductionConfig(order="grouped"))
    ).run(force=False)
    assert [message.group_id for message in result.messages] == ["A", "B"]
    assert await Characters().count(result.messages) <= 100


async def test_grouped_requires_assignments():
    with pytest.raises(ConfigurationError, match="explicit group"):
        await runner(history(), strategy=GroupedReduction()).run(force=False)


class OverlappingGroups(GroupingPolicy):
    @override
    async def assign(self, messages: Sequence[Message]) -> Sequence[GroupAssignment]:
        return (GroupAssignment(0, "A", 0, 10), GroupAssignment(0, "B", 5, 15))


async def test_group_assignments_must_not_overlap():
    with pytest.raises(ConfigurationError, match="overlap"):
        await runner(
            history(),
            strategy=GroupedReduction(GroupedReductionConfig(grouping=OverlappingGroups())),
        ).run(force=False)


async def test_hard_keep_is_not_silently_removed():
    with pytest.raises(ReductionError, match="unchanged"):
        await runner(history(), keep_from=0).run(force=False)


async def test_implicit_keep_can_be_adapted():
    original = history(6)
    result = await runner(original, target=350, keep_from=0, adaptive=True).run(force=False)
    assert await Characters().count(result.messages) <= 350
    assert result.messages[-1] is original[-1]


async def test_tool_exchange_is_replaced_as_a_whole():
    messages = [
        Message("user", "start"),
        Message("assistant", "", id="call", tool_calls=(ToolCall("c", "read"),)),
        Message("tool", "x" * 1200, id="result", tool_call_id="c"),
        Message("user", "end"),
    ]
    result = await runner(messages, target=200, summary=500).run(force=False)
    assert await Characters().count(result.messages) <= 200
    assert all(message.role != "tool" for message in result.messages)
    assert any(record.source_ids for record in result.records)


async def test_model_that_never_shrinks_is_bounded():
    model = FakeModel("x" * 600)
    with pytest.raises(ReductionError, match="did not reduce"):
        await runner(history(), model=model).run(force=False)


async def test_strategy_chunks_do_not_expose_message_text():
    plan = await SequentialReduction().plan(
        [ReductionChunk(tokens=1, sources=()), ReductionChunk(tokens=1, sources=())]
    )
    assert plan.groups == ((0, 1),)


async def test_engine_enforces_the_actual_budget_and_adapts_the_default_keep():
    model = FakeModel("S")
    counter = Characters()
    async with ContextSummarizer(
        ContextSageConfig(
            model=model,
            budget=BudgetConfig(
                target=ModelBudget(500),
                summary=ModelBudget(500),
                target_counter=counter,
                summary_counter=counter,
            ),
            reduction=ReductionConfig(summary_prompt="Summarize:\n{messages}"),
            analysis=AnalysisConfig(
                parsing=ParsingOptions(code_detector=None, backend=AsyncExecutionBackend())
            ),
        )
    ) as engine:
        result = await engine.summarize(SummarizationRequest(messages=history()))
    assert result.event is not None
    assert await counter.count(result.messages) <= 500
    assert result.event.output_tokens <= result.event.available_tokens
    assert result.event.model_calls == len(model.requests) > 1
    assert all(len(request[0].content) <= 500 for request in model.requests)
