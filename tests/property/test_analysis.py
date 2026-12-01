from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from parsefabric.execution import AsyncExecutionBackend

from contextsage import (
    AnalysisConfig,
    BalancedPolicy,
    BudgetConfig,
    ContextSageConfig,
    ContextSummarizer,
    Fact,
    MaximumCompressionPolicy,
    MaximumPreservationPolicy,
    ModelBudget,
    ParsingOptions,
    ReductionConfig,
    ReductionError,
    SummarizationRequest,
    TokenizerTokenCounter,
)
from contextsage._pipeline.models import Kind, Preservation, Unit
from contextsage._pipeline.pipeline import _retain_facts
from contextsage._pipeline.preservation import classify
from contextsage._pipeline.recovery import restate
from contextsage._pipeline.relationships import MAX_DISTINCT_VALUES, find_contradictions
from contextsage._pipeline.validation import orphaned_tool_results, validate
from tests.property.strategies import SENTENCES, conversations, documents
from tests.support.builders import FailingModel, FakeModel, pipeline, tool, user

if TYPE_CHECKING:
    from parsefabric import LanguageModel

    from contextsage import Message, PreservationPolicy
    from contextsage._pipeline.models import Analysis
    from contextsage._pipeline.pipeline import Pipeline
    from contextsage.config import ContextSize

POLICIES = (MaximumPreservationPolicy(), BalancedPolicy(), MaximumCompressionPolicy())
PIPELINES: dict[PreservationPolicy, Pipeline] = {
    policy: asyncio.run(pipeline(policy)) for policy in POLICIES
}
BALANCED = POLICIES[1]


def analyze(messages: list[Message], policy: PreservationPolicy = BALANCED) -> Analysis:
    return asyncio.run(PIPELINES[policy].prepare(messages)).analysis


def rewrite(
    model: LanguageModel, messages: list[Message], *, threshold: int, keep: ContextSize
) -> tuple[Message, ...] | None:
    async def run() -> tuple[Message, ...] | None:
        parsing = ParsingOptions(code_detector=None, backend=AsyncExecutionBackend())
        async with ContextSummarizer(
            ContextSageConfig(
                model=model,
                budget=BudgetConfig(
                    target=ModelBudget(128_000),
                    summary=ModelBudget(128_000),
                    target_counter=TokenizerTokenCounter(),
                    summary_counter=TokenizerTokenCounter(),
                ),
                reduction=ReductionConfig(trigger=("tokens", threshold), keep=keep),
                analysis=AnalysisConfig(parsing=parsing),
            )
        ) as summarizer:
            result = await summarizer.summarize(
                SummarizationRequest(messages=messages, thread_id="property")
            )
        return None if result.event is None else result.messages

    return asyncio.run(run())


def assert_valid(history: tuple[Message, ...] | list[Message]) -> None:
    assert orphaned_tool_results(history) == ()
    conversation = [message for message in history if message.role != "system"]
    assert conversation[0].role == "user"


@given(conversations())
def test_importance_is_bounded_and_facts_contain_what_they_require(messages):
    analysis = analyze(messages)
    assert all(0.0 <= item.value <= 1.0 for item in analysis.importance.values())
    statements = [fact.statement for fact in analysis.facts]
    assert len(statements) == len(set(statements))
    for fact in analysis.facts:
        assert fact.required
        assert all(part.casefold() in fact.statement.casefold() for part in fact.required)


@given(conversations(), st.sampled_from(POLICIES))
def test_compaction_preserves_every_originally_stated_fact_and_its_parts(messages, policy):
    prepared = asyncio.run(PIPELINES[policy].prepare(messages))
    facts = prepared.analysis.facts
    missing_before = set(validate(messages, facts).missing)
    assert set(validate(prepared.messages, facts).missing) <= missing_before
    parts = tuple(
        Fact(fact.statement, (part,)) for fact in missing_before for part in fact.required
    )
    assert set(validate(prepared.messages, parts).missing) <= set(validate(messages, parts).missing)


@given(
    st.lists(
        st.tuples(
            st.text(min_size=1, max_size=24).filter(str.strip),
            st.text(max_size=24),
        ),
        min_size=1,
        max_size=8,
    )
)
def test_fact_guard_never_loses_facts_present_in_the_original(rewrites):
    messages = [user(original) for original, _ in rewrites]
    units = tuple(
        Unit(str(index), index, "user", Kind.TEXT, message.content, 1, (), ())
        for index, message in enumerate(messages)
    )
    replacements = {str(index): rewritten for index, (_, rewritten) in enumerate(rewrites)}
    facts = tuple(
        Fact(f"fact {index}", (original,)) for index, (original, _) in enumerate(rewrites)
    )
    compacted, _ = _retain_facts(messages, units, replacements, facts)
    assert set(validate(compacted, facts).missing) <= set(validate(messages, facts).missing)


@given(conversations())
def test_policies_are_ordered(messages):
    analysis = analyze(messages)
    levels = [classify(analysis.units, analysis.importance, (), policy) for policy in POLICIES]

    def kept(index: int, accepted: set[Preservation]) -> set[str]:
        return {unit_id for unit_id, level in levels[index].items() if level in accepted}

    for accepted in ({Preservation.MUST}, {Preservation.MUST, Preservation.SHOULD}):
        assert kept(0, accepted) >= kept(1, accepted) >= kept(2, accepted)


@given(
    st.lists(
        st.lists(
            st.tuples(
                st.sampled_from(["status", "region", "mode", "owner", "tier"]),
                st.sampled_from(["a", "b", "c", "d", "e", "f"]),
            ),
            min_size=1,
            max_size=4,
        ),
        min_size=1,
        max_size=8,
    )
)
def test_contradictions_are_bounded_and_cross_message(assertions):
    messages = [
        tool(" ".join(f"{key}={value}" for key, value in pairs), call=f"c{i}", id=f"t{i}")
        for i, pairs in enumerate(assertions)
    ]
    units = analyze(messages).units
    contradictions = find_contradictions(units)
    keys = {contradiction.key for contradiction in contradictions}
    pairs = MAX_DISTINCT_VALUES * (MAX_DISTINCT_VALUES - 1) // 2
    assert len(contradictions) <= pairs * len(keys)
    by_id = {unit.unit_id: unit for unit in units}
    for contradiction in contradictions:
        first, second = by_id[contradiction.unit_a], by_id[contradiction.unit_b]
        assert first.message_index != second.message_index
        assert contradiction.value_a.casefold() != contradiction.value_b.casefold()


@given(conversations())
def test_restating_missing_facts_always_satisfies_validation(messages):
    facts = analyze(messages).facts
    summary = [user("Unrelated summary.")]
    restated = restate(summary, validate(summary, facts).missing)
    assert validate(restated, facts).missing == ()


@settings(max_examples=25, deadline=None)
@given(
    conversations(),
    st.integers(min_value=1, max_value=600),
    st.integers(min_value=1, max_value=5),
)
def test_summarizer_always_returns_a_valid_history(messages, threshold, keep):
    rewritten = rewrite(FakeModel(), messages, threshold=threshold, keep=("messages", keep))
    if rewritten is not None:
        assert_valid(rewritten)


@settings(max_examples=15, deadline=None)
@given(conversations(), st.integers(min_value=1, max_value=4))
def test_failing_summary_models_never_silently_discard_history(messages, keep):
    original = tuple(messages)
    if len([message for message in messages if message.role != "system"]) > keep:
        with pytest.raises(ReductionError, match="summary model failed"):
            rewrite(FailingModel(), messages, threshold=1, keep=("messages", keep))
    else:
        rewritten = rewrite(FailingModel(), messages, threshold=1, keep=("messages", keep))
        if rewritten is not None:
            assert_valid(rewritten)
    assert tuple(messages) == original


@given(SENTENCES, documents())
def test_analysis_is_deterministic(question, text):
    messages = [user(question, id="h"), tool(text, call="c", id="t")]
    first, second = analyze(messages), analyze(messages)
    assert first.units == second.units
    assert first.facts == second.facts
    assert dict(first.preservation) == dict(second.preservation)
    assert dict(first.importance) == dict(second.importance)
