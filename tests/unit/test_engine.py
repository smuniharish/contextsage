from __future__ import annotations

import asyncio
import re
from dataclasses import replace
from typing import TYPE_CHECKING, Any, override

import pytest
from agxai import (
    FinishRunRequest,
    InMemoryProvenanceStore,
    MemoryOperation,
    ProvenanceLink,
    StartRunRequest,
    XAIConfig,
    XAIRuntime,
)
from parsefabric.builtins import CodeDetector
from parsefabric.execution import AsyncExecutionBackend, ExecutionBackend

from contextsage import (
    DEFAULT_IDENTIFIER_PATTERNS,
    AnalysisConfig,
    BalancedPolicy,
    BudgetConfig,
    ConfigurationError,
    ContextSageConfig,
    ContextSageError,
    ContextSummarizer,
    EventSink,
    Fact,
    LineageDeletion,
    LineageQuery,
    MaximumCompressionPolicy,
    Message,
    ModelBudget,
    ParsingOptions,
    ReductionConfig,
    ReductionError,
    SummarizationEvent,
    SummarizationRequest,
    SummarizationResult,
    SummaryLineage,
    TokenCounter,
    TokenizerTokenCounter,
)
from contextsage._pipeline.pipeline import Pipeline
from tests.support.builders import (
    FailingModel,
    FakeModel,
    assistant,
    incident_history,
    prepare,
    system,
    tool,
    user,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from agxai import CanonicalEvent, Execution
    from parsefabric import ChatMessage, LanguageModel, ParseRequest, ParseResult

    from contextsage._pipeline.models import Prepared


class Sink(EventSink):
    def __init__(self, error: BaseException | None = None) -> None:
        self.events: list[SummarizationEvent] = []
        self.calls: list[str] = []
        self.error = error

    @override
    async def emit(self, event: SummarizationEvent) -> None:
        self.events.append(event)

    @override
    async def flush(self) -> None:
        self.calls.append("flush")
        if self.error is not None:
            raise self.error

    @override
    async def close(self) -> None:
        self.calls.append("close")


class Backend(AsyncExecutionBackend):
    def __init__(self, error: Exception | None = None) -> None:
        super().__init__()
        self.error = error
        self.shutdowns = 0

    @override
    async def execute(self, request: ParseRequest) -> ParseResult:
        if self.error is not None:
            raise self.error
        return await super().execute(request)

    @override
    async def shutdown(self) -> None:
        self.shutdowns += 1


class BrokenDetector(CodeDetector):
    languages = ("python",)

    @override
    async def prepare(self) -> None:
        raise OSError("offline")

    @override
    async def detect(self, text: str) -> str | None:
        return None


class BrokenStore(InMemoryProvenanceStore):
    @override
    async def write(self, item: Execution | ProvenanceLink | CanonicalEvent) -> None:
        raise RuntimeError("database down")


class MetadataCounter(TokenCounter):
    @override
    async def count(self, messages: Sequence[Message]) -> int:
        return sum(
            len(message.content) + (1000 if message.is_summary and message.id else 0)
            for message in messages
        )


@pytest.mark.parametrize("value", [-1, True, 1.5, None])
async def test_invalid_token_counts_never_produce_a_noop(value: Any):
    class InvalidCounter(TokenCounter):
        @override
        async def count(self, messages: Sequence[Message]) -> int:
            return value

    async with summarizer(token_counter=InvalidCounter()) as engine:
        with pytest.raises(ReductionError, match="non-negative integer"):
            await engine.summarize(SummarizationRequest(messages=chat(1)))


def chat(count: int) -> list[Message]:
    return [user(f"hello number {index}", id=f"m{index}") for index in range(count)]


def summarizer(
    model: LanguageModel | None = None,
    *,
    backend: ExecutionBackend | None = None,
    **arguments: Any,
) -> ContextSummarizer:
    trigger = arguments.pop("trigger", ("messages", 4))
    keep = arguments.pop("keep", ("messages", 2))
    target = arguments.pop("target_budget", ModelBudget(128_000))
    summary = arguments.pop("summary_budget", ModelBudget(128_000))
    counter = arguments.pop("token_counter", TokenizerTokenCounter())
    summary_counter = arguments.pop("summary_token_counter", counter)
    parsing = arguments.pop(
        "parsing", ParsingOptions(code_detector=None, backend=backend or Backend())
    )
    policy = arguments.pop("policy", BalancedPolicy())
    patterns = arguments.pop("identifier_patterns", DEFAULT_IDENTIFIER_PATTERNS)
    sink = arguments.pop("sink", Sink())
    runtime = arguments.pop("runtime", None)
    propagate = arguments.pop("propagate_errors", ())
    return ContextSummarizer(
        ContextSageConfig(
            model=model or FakeModel(),
            budget=BudgetConfig(
                target=target,
                summary=summary,
                target_counter=counter,
                summary_counter=summary_counter,
            ),
            analysis=AnalysisConfig(policy=policy, parsing=parsing, identifier_patterns=patterns),
            reduction=ReductionConfig(trigger=trigger, keep=keep, **arguments),
            sink=sink,
            runtime=runtime,
            propagate_errors=propagate,
        )
    )


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"policy": object()}, "policy"),
        ({"token_counter": object()}, "target_counter"),
        ({"parsing": object()}, "parsing"),
        ({"sink": object()}, "sink"),
        ({"runtime": object()}, "runtime"),
        ({"summary_prompt": "no placeholder"}, "summary_prompt"),
        ({"max_chunk_tokens": 0}, "max_chunk_tokens"),
        ({"max_chunk_tokens": True}, "max_chunk_tokens"),
        ({"identifier_patterns": ["INC-\\d+"]}, "identifier_patterns"),
        ({"identifier_patterns": [re.compile(b"x")]}, "identifier_patterns"),
        ({"propagate_errors": ValueError}, "propagate_errors"),
        ({"propagate_errors": [int]}, "propagate_errors"),
    ],
)
def test_invalid_arguments_are_rejected(arguments, message):
    with pytest.raises(ConfigurationError, match=message):
        summarizer(**arguments)


def test_model_must_be_a_language_model():
    with pytest.raises(ConfigurationError, match=r"parsefabric\.LanguageModel"):
        ContextSummarizer(
            ContextSageConfig(
                model=object(),  # type: ignore[arg-type]
                budget=BudgetConfig(
                    target=ModelBudget(128_000),
                    summary=ModelBudget(128_000),
                    target_counter=TokenizerTokenCounter(),
                    summary_counter=TokenizerTokenCounter(),
                ),
            )
        )


async def test_defaults_are_created_and_closed():
    engine = ContextSummarizer(
        ContextSageConfig(
            model=FakeModel(),
            budget=BudgetConfig(
                target=ModelBudget(128_000),
                summary=ModelBudget(128_000),
                target_counter=TokenizerTokenCounter(),
                summary_counter=TokenizerTokenCounter(),
            ),
        )
    )
    assert engine.policy.name == "BalancedPolicy"
    assert type(engine.sink).__name__ == "LoggingEventSink"
    assert engine.runtime.config.application_id == "contextsage"
    await engine.prepare()
    await engine.aclose()
    await engine.aclose()


async def test_history_below_the_trigger_is_left_alone():
    model = FakeModel()
    async with summarizer(model) as engine:
        assert (await engine.summarize(SummarizationRequest(messages=chat(3)))).event is None
    assert model.requests == []


async def test_an_explicit_trigger_with_a_hard_keep_can_leave_history_unchanged():
    async with summarizer(trigger=("messages", 1), keep=("messages", 20)) as engine:
        assert (
            await engine.summarize(SummarizationRequest(messages=[user("hello")]))
        ).event is None


class PreparedPipeline(Pipeline):
    def __init__(self, value: Prepared) -> None:
        self.value = value

    @override
    async def prepare(self, messages: Sequence[Message]) -> Prepared:
        return self.value


async def test_analysis_cannot_change_source_count_or_protected_text():
    original = [user("PIN=007")]
    prepared = await prepare(original)
    pipeline = PreparedPipeline(replace(prepared, messages=[]))
    async with summarizer(trigger=("messages", 1)) as engine:
        engine._pipeline = pipeline
        with pytest.raises(ReductionError, match="number of source"):
            await engine.summarize(SummarizationRequest(messages=original))
    pipeline.value = replace(prepared, messages=[user("PIN=008")])
    async with summarizer(trigger=("messages", 1)) as engine:
        engine._pipeline = pipeline
        with pytest.raises(ReductionError, match="protected text"):
            await engine.summarize(
                SummarizationRequest(messages=original, protected_texts=("PIN=007",))
            )


async def test_compaction_only_fact_restatement_gets_a_real_summary_identity():
    prepared = await prepare([user("Use order ORD-2207.", id="source")])
    pipeline = PreparedPipeline(replace(prepared, messages=[user("details were compacted")]))
    async with summarizer(trigger=("messages", 1), keep=("messages", 20)) as engine:
        engine._pipeline = pipeline
        result = await engine.summarize(
            SummarizationRequest(messages=[user("Use order ORD-2207.")])
        )
    assert result.event is not None
    assert result.event.summary_id
    assert result.messages[0].lineage is not None
    assert "ORD-2207" in result.messages[0].content


async def test_post_stamping_metadata_cannot_exceed_the_target_budget():
    prepared = await prepare([user("Use order ORD-2207.", id="source")])
    pipeline = PreparedPipeline(replace(prepared, messages=[user("details were compacted")]))
    async with summarizer(
        trigger=("messages", 1),
        keep=("messages", 20),
        target_budget=ModelBudget(300),
        token_counter=MetadataCounter(),
    ) as engine:
        engine._pipeline = pipeline
        with pytest.raises(ReductionError, match="final history exceeds"):
            await engine.summarize(SummarizationRequest(messages=[user("Use order ORD-2207.")]))


async def test_provenance_records_without_source_ids_do_not_write_empty_links():
    async with summarizer() as engine:
        result = await engine.summarize(
            SummarizationRequest(messages=[user("hello") for _ in range(5)])
        )
    assert result.event is not None


async def test_old_messages_are_summarized_and_recent_ones_kept():
    sink = Sink()
    model = FakeModel("They greeted each other.")
    async with summarizer(model, sink=sink) as engine:
        result = await engine.summarize(
            SummarizationRequest(messages=[system(), *chat(5)], thread_id="t1")
        )
    assert result.event is not None
    first, summary, *kept = result.messages
    assert first.role == "system"
    assert summary.is_summary
    assert summary.lineage is not None
    assert summary.lineage.generation == 1
    assert summary.id == summary.lineage.summary_id
    assert "They greeted each other." in summary.content
    assert [message.id for message in kept] == ["m3", "m4"]
    assert result.event.validation_status == "passed"
    assert result.event.recovery_status == "none_needed"
    assert result.event.thread_id == "t1"
    assert sink.events == [result.event]
    assert result.event.model_calls == 1
    assert "hello number 0" in model.requests[0][0].content
    assert "hello number 2" in model.requests[-1][0].content
    assert all("hello number 4" not in request[0].content for request in model.requests)


async def test_lineage_links_every_summarized_message():
    async with summarizer() as engine:
        result = await engine.summarize(SummarizationRequest(messages=chat(5), thread_id="t1"))
        assert result.event is not None
        summary_id = result.event.summary_id
        assert summary_id is not None
        links = await engine.lineage(LineageQuery(summary_id=summary_id, thread_id="t1"))
        assert {link.source_id for link in links} == {"m0", "m1", "m2"}
        assert await engine.lineage(LineageQuery(summary_id=summary_id, thread_id="other")) == ()
        assert await engine.delete_lineage(LineageDeletion(thread_id="other")) == 0
        assert await engine.delete_lineage(LineageDeletion(thread_id="t1")) == len(links)
        assert await engine.lineage(LineageQuery(summary_id=summary_id, thread_id="t1")) == ()


async def test_lineage_is_isolated_between_graphs_sharing_a_thread_id():
    async with summarizer() as engine:
        ids: dict[str | None, str] = {}
        for graph in ("billing", "support", None):
            result = await engine.summarize(
                SummarizationRequest(messages=chat(5), thread_id="shared", graph_id=graph)
            )
            assert result.event is not None
            assert result.event.summary_id is not None
            ids[graph] = result.event.summary_id

        async def links(graph: str | None, summary: str | None = None) -> set[str]:
            query = LineageQuery(
                summary_id=summary or ids[graph], thread_id="shared", graph_id=graph
            )
            return {str(link.target_id) for link in await engine.lineage(query)}

        assert await links("billing") == {ids["billing"]}
        assert await links("support", ids["billing"]) == set()
        assert await links(None) == {ids[None]}
        deleted = await engine.delete_lineage(
            LineageDeletion(thread_id="shared", graph_id="billing")
        )
        assert deleted == 3
        assert await links("billing") == set()
        assert await links("support") == {ids["support"]}
        assert await links(None) == {ids[None]}


async def test_summaries_without_a_thread_record_no_shared_lineage():
    class RecordingStore(InMemoryProvenanceStore):
        def __init__(self) -> None:
            super().__init__()
            self.writes: list[object] = []

        @override
        async def write(self, item: Execution | ProvenanceLink | CanonicalEvent) -> None:
            self.writes.append(item)
            await super().write(item)

    store = RecordingStore()
    runtime = XAIRuntime(XAIConfig(application_id="contextsage"))
    runtime.register(store)
    async with summarizer(runtime=runtime) as engine:
        result = await engine.summarize(SummarizationRequest(messages=chat(5)))
    assert result.event is not None
    assert result.event.summary_id is not None
    assert store.writes == []
    await runtime.close()


async def test_summaries_of_summaries_increase_the_generation():
    async with summarizer() as engine:
        first = await engine.summarize(SummarizationRequest(messages=chat(5), thread_id="t"))
        assert first.event is not None
        history = [*first.messages, *chat(8)[5:]]
        second = await engine.summarize(SummarizationRequest(messages=history, thread_id="t"))
        assert second.event is not None
        assert second.event.summary_id is not None
        links = await engine.lineage(
            LineageQuery(summary_id=second.event.summary_id, thread_id="t")
        )
    assert second.event is not None
    summary = second.messages[0]
    assert summary.lineage is not None
    assert summary.lineage.generation > first.event.generation
    assert first.event.summary_id in {link.source_id for link in links}
    assert second.event.generation == summary.lineage.generation


async def test_missing_facts_are_restated_and_carried_forward():
    async with summarizer(keep=("messages", 1)) as engine:
        result = await engine.summarize(
            SummarizationRequest(messages=incident_history(), thread_id="t")
        )
        assert result.event is not None
        assert result.event.validation_status == "failed_recovered"
        assert result.event.recovery_status == "restated_facts"
        text = "\n".join(message.content for message in result.messages)
        assert "INC-9931" in text
        summary = next(message for message in result.messages if message.is_summary)
        assert summary.lineage is not None
        assert summary.lineage.facts
        later = await engine.summarize(
            SummarizationRequest(messages=[*result.messages, *chat(4)], thread_id="t")
        )
    assert later.event is not None
    assert "INC-9931" in "\n".join(message.content for message in later.messages)


async def test_a_correction_requires_its_relationship_not_only_its_new_value():
    correction = "No, use green instead of red."
    history = [
        user("Choose red.", id="first"),
        user(correction, id="correction"),
        assistant("Understood.", id="ack"),
        user("Continue.", id="recent"),
    ]
    async with summarizer(FakeModel("The choice is green.")) as engine:
        result = await engine.summarize(SummarizationRequest(messages=history))
    assert result.event is not None
    assert correction in "\n".join(message.content for message in result.messages)


async def test_failure_evidence_and_decisions_survive_in_chronological_order():
    lines = [
        "2026-01-01T10:00:00Z ERROR request timed out",
        "2026-01-01T10:01:00Z ERROR worker OOM",
        "2026-01-01T10:02:00Z WARN worker restarted",
        "2026-01-01T10:03:00Z ERROR authentication failed",
    ]
    decision = "Decision: roll back the deployment."
    history = [
        user("Investigate the service.", id="question"),
        assistant(id="call", calls=("logs",)),
        tool("\n".join(lines), call="logs", id="result"),
        assistant(decision, id="decision"),
        user("Continue.", id="recent"),
    ]
    async with summarizer(FakeModel("The service had issues.")) as engine:
        result = await engine.summarize(SummarizationRequest(messages=history))
    assert result.event is not None
    text = "\n".join(message.content for message in result.messages)
    assert all(line in text for line in lines)
    assert [text.index(line) for line in lines] == sorted(text.index(line) for line in lines)
    assert decision in text


async def test_mixed_mcp_json_rag_code_and_sql_keep_their_critical_relationships():
    mcp = '{"customer_id": "cust-442", "balance": 71}'
    evidence = "Refunds need approval: https://example.org/policy/refunds"
    search = f"Top result:\n{evidence}"
    code = "```python\nfrom billing import refund\nrefund(order_id)\n```"
    sql = "```sql\nSELECT order_id, status FROM orders;\n```"
    history = [
        user("Always cite sources.", id="instruction"),
        assistant(id="calls", calls=("mcp", "search")),
        tool(mcp, call="mcp", id="mcp-result"),
        tool(search, call="search", id="search-result"),
        assistant(f"Implementation:\n{code}\nQuery:\n{sql}", id="code"),
        user("Continue.", id="recent"),
    ]
    async with summarizer(FakeModel("A refund was discussed."), keep=("messages", 1)) as engine:
        result = await engine.summarize(SummarizationRequest(messages=history))
    assert result.event is not None
    text = "\n".join(message.content for message in result.messages)
    assert '"customer_id": "cust-442"' in text
    assert evidence in text
    assert code in text
    assert sql in text


@pytest.mark.parametrize("protected", [(), ("unterminated",)])
async def test_malformed_json_is_retained_verbatim_when_other_history_is_summarized(
    caplog, protected
):
    malformed = '  {"unterminated": [1,\nnot json  '
    history = [user(malformed, id="bad"), *chat(5)]
    async with summarizer() as engine:
        result = await engine.summarize(
            SummarizationRequest(messages=history, protected_texts=protected)
        )
    assert result.event is not None
    preserved = next(message for message in result.messages if message.id == "bad")
    assert preserved.content == malformed
    assert not preserved.rewritable
    assert "preserving its message verbatim" in caplog.text


async def test_a_corrupt_carried_fact_cannot_be_silently_discarded():
    history = [
        Message(
            "user",
            "An earlier summary.",
            id="summary",
            lineage=SummaryLineage("summary", facts=(Fact("different", ("required",)),)),
        ),
        *chat(4),
    ]
    async with summarizer() as engine:
        with pytest.raises(ReductionError, match="lineage"):
            await engine.summarize(SummarizationRequest(messages=history))


@pytest.mark.parametrize("cancel_first", [False, True])
async def test_close_waits_for_inflight_summarization_before_closing_resources(cancel_first):
    class BlockingModel(FakeModel):
        def __init__(self) -> None:
            super().__init__()
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        @override
        async def complete(self, messages: Sequence[ChatMessage]) -> str:
            self.started.set()
            await self.release.wait()
            return await super().complete(messages)

    model = BlockingModel()
    sink = Sink()
    engine = summarizer(model, sink=sink)
    work = asyncio.create_task(engine.summarize(SummarizationRequest(messages=chat(5))))
    await model.started.wait()
    closing = asyncio.create_task(engine.aclose())
    another_close = asyncio.create_task(engine.aclose())
    try:
        done, _ = await asyncio.wait({closing}, timeout=0.05)
        assert not done
        assert sink.calls == []
        with pytest.raises(ContextSageError, match="closed"):
            await engine.summarize(SummarizationRequest(messages=chat(1)))
        if cancel_first:
            closing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await closing
        assert not another_close.done()
    finally:
        model.release.set()
        results = await asyncio.gather(work, closing, another_close, return_exceptions=True)
    assert isinstance(results[0], SummarizationResult)
    assert isinstance(results[1], asyncio.CancelledError) if cancel_first else results[1] is None
    assert results[2] is None
    assert sink.calls == ["flush"]


async def test_concurrent_requests_share_the_model_concurrency_limit():
    class BlockingModel(FakeModel):
        def __init__(self) -> None:
            super().__init__()
            self.started = asyncio.Event()
            self.release = asyncio.Event()
            self.calls = 0
            self.running = 0
            self.peak = 0

        @override
        async def complete(self, messages: Sequence[ChatMessage]) -> str:
            self.calls += 1
            self.running += 1
            self.peak = max(self.peak, self.running)
            self.started.set()
            try:
                await self.release.wait()
                return await super().complete(messages)
            finally:
                self.running -= 1

    model = BlockingModel()
    async with summarizer(model, max_concurrency=1) as engine:
        requests = [
            SummarizationRequest(
                messages=[user(marker), *chat(5)],
                thread_id=marker,
                protected_texts=(marker,),
            )
            for marker in ("first-context", "second-context")
        ]
        tasks = [asyncio.create_task(engine.summarize(request)) for request in requests]
        try:
            await model.started.wait()
            await asyncio.sleep(0.05)
            assert model.calls == 1
        finally:
            model.release.set()
            results = await asyncio.gather(*tasks)
    assert model.calls == 2
    assert model.peak == 1
    for request, result in zip(requests, results, strict=True):
        assert result.event is not None
        assert request.thread_id is not None
        assert result.event.thread_id == request.thread_id
        assert any(request.thread_id in message.content for message in result.messages)


async def test_requests_from_a_different_event_loop_fail_explicitly():
    async with summarizer() as engine:
        await engine.summarize(SummarizationRequest(messages=chat(1)))
        with pytest.raises(ContextSageError, match="another event loop"):
            await asyncio.to_thread(
                lambda: asyncio.run(engine.summarize(SummarizationRequest(messages=chat(1))))
            )


async def test_cross_loop_close_runs_on_the_owning_loop():
    engine = summarizer()
    await engine.summarize(SummarizationRequest(messages=chat(1)))
    await asyncio.to_thread(lambda: asyncio.run(engine.aclose()))
    with pytest.raises(ContextSageError, match="closed"):
        await engine.summarize(SummarizationRequest(messages=chat(1)))


def test_validation_cannot_be_disabled():
    with pytest.raises(TypeError, match="validation_enabled"):
        ReductionConfig(validation_enabled=False)  # type: ignore[call-arg]


async def test_orphaned_tool_results_are_rejected():
    history = [*chat(4), tool("late result", call="gone", id="t9")]
    async with summarizer() as engine:
        with pytest.raises(ReductionError, match="tool result without its call"):
            await engine.summarize(SummarizationRequest(messages=history))


async def test_compaction_alone_still_rewrites_the_history():
    async with summarizer(
        keep=("messages", 50), trigger=("messages", 2), policy=MaximumCompressionPolicy()
    ) as engine:
        result = await engine.summarize(SummarizationRequest(messages=incident_history()))
    assert result.event is not None
    assert result.event.summary_id is None
    assert result.event.generation == 0
    assert result.event.compacted_units > 0
    assert result.event.validation_status == "passed"
    assert not any(message.is_summary for message in result.messages)


async def test_compaction_only_carries_per_call_protections_without_a_summary():
    history = incident_history()
    async with summarizer(
        keep=("messages", 50),
        trigger=("messages", 2),
        policy=MaximumCompressionPolicy(),
    ) as engine:
        result = await engine.summarize(
            SummarizationRequest(messages=history, protected_texts=("Any update?",))
        )
    assert result.event is not None
    assert result.event.model_calls == 0
    preserved = next(message for message in result.messages if "Any update?" in message.content)
    assert any(
        preserved.content[span.start : span.end] == "Any update?"
        for span in preserved.protected_spans
    )


async def test_nothing_to_summarize_or_compact_returns_none():
    async with summarizer(keep=("messages", 50)) as engine:
        assert (await engine.summarize(SummarizationRequest(messages=chat(5)))).event is None


async def test_summary_prompt_is_applied_to_every_request():
    model = FakeModel()
    async with summarizer(
        model, summary_prompt="Condense:\n{messages}", max_chunk_tokens=None
    ) as engine:
        await engine.summarize(SummarizationRequest(messages=chat(5)))
    assert all(request[0].content.startswith("Condense:\n") for request in model.requests)
    assert "hello number 0" in model.requests[0][0].content


@pytest.mark.parametrize("model", [FakeModel("   "), FailingModel()])
async def test_model_failures_are_reported_without_trimming(model):
    history = chat(6)
    async with summarizer(model) as engine:
        with pytest.raises(ReductionError, match="summary model"):
            await engine.summarize(SummarizationRequest(messages=history))
    assert [message.id for message in history] == [f"m{index}" for index in range(6)]


async def test_model_failure_does_not_return_a_partial_history():
    async with summarizer(FailingModel(), keep=("messages", 1)) as engine:
        with pytest.raises(ReductionError, match="summary model failed"):
            await engine.summarize(SummarizationRequest(messages=incident_history(), thread_id="t"))


async def test_propagated_errors_are_re_raised():
    class InterruptError(Exception):
        pass

    async with summarizer(
        FailingModel(InterruptError()), propagate_errors=[InterruptError]
    ) as engine:
        with pytest.raises(InterruptError):
            await engine.summarize(SummarizationRequest(messages=chat(5)))


async def test_analysis_failure_is_reported():
    async with summarizer(backend=Backend(RuntimeError("worker died"))) as engine:
        with pytest.raises(ReductionError, match="analysis failed") as raised:
            await engine.summarize(SummarizationRequest(messages=chat(5)))
    assert isinstance(raised.value.__cause__, RuntimeError)


async def test_missing_grammars_fail_before_summarization():
    options = ParsingOptions(code_detector=BrokenDetector(), backend=Backend())
    model = FakeModel()
    async with ContextSummarizer(
        ContextSageConfig(
            model=model,
            budget=BudgetConfig(
                target=ModelBudget(128_000),
                summary=ModelBudget(128_000),
                target_counter=TokenizerTokenCounter(),
                summary_counter=TokenizerTokenCounter(),
            ),
            reduction=ReductionConfig(trigger=("messages", 4), keep=("messages", 2)),
            analysis=AnalysisConfig(parsing=options),
            sink=Sink(),
        )
    ) as engine:
        with pytest.raises(ConfigurationError, match="offline"):
            await engine.prepare()
        with pytest.raises(ConfigurationError, match="offline"):
            await engine.summarize(SummarizationRequest(messages=chat(5)))
    assert not model.requests


async def test_non_messages_are_rejected():
    async with summarizer() as engine:
        with pytest.raises(ConfigurationError, match=r"contextsage\.Message"):
            await engine.summarize(SummarizationRequest(messages=["hello"]))  # type: ignore[list-item]


async def test_closed_summarizer_refuses_work():
    engine = summarizer()
    await engine.aclose()
    with pytest.raises(ContextSageError, match="closed"):
        await engine.summarize(SummarizationRequest(messages=chat(5)))


async def test_provided_resources_are_flushed_not_closed():
    sink, backend = Sink(), Backend()
    runtime = XAIRuntime(XAIConfig(application_id="contextsage"))
    engine = summarizer(sink=sink, backend=backend, runtime=runtime)
    await engine.summarize(SummarizationRequest(messages=chat(5)))
    await engine.aclose()
    assert sink.calls == ["flush"]
    assert backend.shutdowns == 0
    assert engine.runtime is runtime
    await runtime.close()


async def test_owned_resources_are_closed():
    sink = Sink()
    engine = ContextSummarizer(
        ContextSageConfig(
            model=FakeModel(),
            budget=BudgetConfig(
                target=ModelBudget(128_000),
                summary=ModelBudget(128_000),
                target_counter=TokenizerTokenCounter(),
                summary_counter=TokenizerTokenCounter(),
            ),
            reduction=ReductionConfig(trigger=("messages", 4), keep=("messages", 2)),
        )
    )
    await engine.summarize(SummarizationRequest(messages=chat(5)))
    await engine.aclose()
    owned = ContextSummarizer(
        ContextSageConfig(
            model=FakeModel(),
            budget=BudgetConfig(
                target=ModelBudget(128_000),
                summary=ModelBudget(128_000),
                target_counter=TokenizerTokenCounter(),
                summary_counter=TokenizerTokenCounter(),
            ),
            sink=sink,
        )
    )
    await owned.aclose()
    assert sink.calls == ["flush"]


async def test_close_failures_are_grouped():
    engine = summarizer(sink=Sink(RuntimeError("flush failed")))
    with pytest.raises(ExceptionGroup) as raised:
        await engine.aclose()
    assert str(raised.value.exceptions[0]) == "flush failed"


async def test_cancellation_during_cleanup_is_propagated_not_grouped():
    engine = summarizer(sink=Sink(asyncio.CancelledError()))
    with pytest.raises(asyncio.CancelledError):
        await engine.aclose()


async def test_closing_after_the_owning_loop_stopped_fails_explicitly():
    engine = summarizer()
    await asyncio.to_thread(
        lambda: asyncio.run(engine.lineage(LineageQuery(summary_id="unknown", thread_id="t")))
    )
    with pytest.raises(ContextSageError, match="owning event loop stops"):
        await engine.aclose()


def test_the_summarizer_requires_a_config_object():
    with pytest.raises(ConfigurationError, match="ContextSageConfig"):
        ContextSummarizer(object())  # type: ignore[arg-type]


async def test_operations_require_their_request_objects():
    async with summarizer() as engine:
        with pytest.raises(ConfigurationError, match="SummarizationRequest"):
            await engine.summarize(chat(1))  # type: ignore[arg-type]
        with pytest.raises(ConfigurationError, match="LineageQuery"):
            await engine.lineage("s1")  # type: ignore[arg-type]
        with pytest.raises(ConfigurationError, match="LineageDeletion"):
            await engine.delete_lineage("t")  # type: ignore[arg-type]


async def test_summaries_are_recorded_as_memory_writes_of_the_active_run():
    runtime = XAIRuntime(XAIConfig(application_id="contextsage"))
    async with summarizer(runtime=runtime) as engine:
        run = await runtime.start_run(
            StartRunRequest(
                context=runtime.context_from_config({"configurable": {"thread_id": "t"}})
            )
        )
        with runtime.activate_run(run):
            result = await engine.summarize(SummarizationRequest(messages=chat(5), thread_id="t"))
        await runtime.finish_run(FinishRunRequest(run=run))
    assert result.event is not None
    assert len(run.execution.memory) == result.event.model_calls
    assert any(memory.memory_id == result.event.summary_id for memory in run.execution.memory)
    assert all(memory.operation is MemoryOperation.WRITE for memory in run.execution.memory)
    assert all(memory.namespace == "contextsage" for memory in run.execution.memory)
    await runtime.close()


async def test_provenance_failures_never_interrupt_summarization(caplog):
    runtime = XAIRuntime(XAIConfig(application_id="contextsage"))
    runtime.register(BrokenStore())
    async with summarizer(runtime=runtime) as engine:
        result = await engine.summarize(SummarizationRequest(messages=chat(5), thread_id="t"))
    assert result.event is not None
    assert "could not record provenance" in caplog.text
    await runtime.close()


async def test_events_never_contain_message_content():
    secret = "the launch code is 0000-SECRET"
    history = [user(secret, id="x"), *chat(4)]
    async with summarizer() as engine:
        result = await engine.summarize(SummarizationRequest(messages=history))
    assert result.event is not None
    assert secret not in repr(result.event.as_dict())


async def test_custom_identifier_patterns_become_facts():
    pattern = re.compile(r"\bORD-\d{6}\b")
    history = [
        user("Track order ORD-123456 please.", id="o1"),
        assistant("Tracking.", id="o2"),
        *chat(4),
    ]
    async with summarizer(identifier_patterns=[*DEFAULT_IDENTIFIER_PATTERNS, pattern]) as engine:
        result = await engine.summarize(SummarizationRequest(messages=history))
    assert result.event is not None
    assert "ORD-123456" in "\n".join(message.content for message in result.messages)
