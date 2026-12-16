"""`ContextSummarizer`: framework-agnostic, information-aware summarization."""

from __future__ import annotations

import asyncio
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Self

from agxai import XAIConfig, XAIRuntime
from opentelemetry import trace
from parsefabric.execution import ThreadExecutionBackend

from contextsage._pipeline.budget import (
    Budget,
    Decision,
    Trigger,
    resolve_keep,
)
from contextsage._pipeline.decomposition import Decomposer
from contextsage._pipeline.lineage import new_summary_id, stamp
from contextsage._pipeline.models import Kind
from contextsage._pipeline.pipeline import Pipeline
from contextsage._pipeline.provenance import ProvenanceRecorder
from contextsage._pipeline.reduction import ReductionRecord, ReductionResult, ReductionRunner
from contextsage._pipeline.window import cutoff
from contextsage.config import (
    ContextSageConfig,
    LineageDeletion,
    LineageQuery,
    SummarizationRequest,
)
from contextsage.errors import ConfigurationError, ContextSageError, ReductionError
from contextsage.events import SummarizationEvent
from contextsage.sinks import LoggingEventSink, deliver
from contextsage.tokens import _CheckedTokenCounter

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence
    from types import TracebackType

    from agxai import ProvenanceLink
    from parsefabric.execution import ExecutionBackend

    from contextsage._pipeline.models import Prepared
    from contextsage.contracts import EventSink, PreservationPolicy
    from contextsage.events import RecoveryStatus, ValidationStatus
    from contextsage.messages import Message

__all__ = ["ContextSummarizer", "SummarizationResult"]

_tracer = trace.get_tracer("contextsage")


@dataclass(frozen=True, slots=True)
class SummarizationResult:
    """The rewritten history and the event describing the rewrite.

    Attributes:
        messages: The history to use from now on. It replaces the whole input
            history, including any leading system messages, which are kept.
        event: Counts, ratios and statuses of the rewrite, or ``None`` when
            no rewrite was needed.
    """

    messages: tuple[Message, ...]
    event: SummarizationEvent | None

    @property
    def changed(self) -> bool:
        """Whether the input history was rewritten."""
        return self.event is not None


@dataclass(frozen=True, slots=True)
class _Outcome:
    messages: list[Message]
    summary_id: str | None
    generation: int
    validation_status: ValidationStatus
    recovery_status: RecoveryStatus
    result: ReductionResult


class ContextSummarizer:
    """Information-aware summarization of an agent's message history.

    `summarize` decides whether the history needs summarizing. When it does,
    ContextSage parses every message with parsefabric into content units
    (prose, JSON, logs, tables, code, stack traces), scores them, decides what
    must be preserved, and compacts structured content according to policy.
    The summary model processes budgeted chunks; ContextSage verifies selected
    facts, exact requirements and tool relationships, restates missing facts,
    and records summary lineage in an agxai provenance store. Summaries may
    change meaning, so these checks do not prove semantic equivalence.

    The engine works with `contextsage.Message` objects, so it fits any agent
    framework: convert native messages with a `contextsage.FrameworkAdapter`,
    or use a ready-made integration such as
    ``contextsage.integrations.langchain``.

    Args:
        config: Validated model, budget, reduction, analysis and resource settings.

    Raises:
        ConfigurationError: If an argument is invalid.
    """

    def __init__(self, config: ContextSageConfig) -> None:
        if not isinstance(config, ContextSageConfig):
            raise ConfigurationError("config must be a ContextSageConfig")
        reduction = config.reduction
        analysis = config.analysis
        target_budget = config.budget.target
        self._model = config.model
        self._policy = analysis.policy
        self._counter = _CheckedTokenCounter(config.budget.target_counter)
        self._summary_counter = _CheckedTokenCounter(config.budget.summary_counter)
        self._strategy = reduction.strategy
        self._max_chunk_tokens = reduction.max_chunk_tokens
        self._max_model_calls = reduction.max_model_calls
        self._max_concurrency = reduction.max_concurrency
        self._model_slots = asyncio.Semaphore(reduction.max_concurrency)
        self._protected_texts = tuple(reduction.protected_texts)
        self._parsing = analysis.parsing
        self._prompt = reduction.summary_prompt
        self._patterns = tuple(analysis.identifier_patterns)
        self._propagate = tuple(config.propagate_errors)
        self._target_budget = target_budget
        self._summary_budget = config.budget.summary
        self._adaptive_keep = (
            reduction.keep is None if reduction.adaptive_keep is None else reduction.adaptive_keep
        )
        self._budget = Budget(
            maximum_context_tokens=target_budget.limit,
            reserved_output_tokens=target_budget.reserved_output_tokens,
            safety_margin=target_budget.safety_margin,
            summarization_overhead_tokens=target_budget.overhead_tokens,
        )
        self._keep = resolve_keep(
            reduction.keep if reduction.keep is not None else ("messages", 20),
            self._budget.maximum_context_tokens,
        )
        self._overflow_trigger = reduction.trigger is None
        self._trigger = Trigger(reduction.trigger, self._budget)
        self._owns_sink = config.sink is None
        self._sink = LoggingEventSink() if config.sink is None else config.sink
        self._owns_runtime = config.runtime is None
        self._runtime = (
            XAIRuntime(XAIConfig(application_id="contextsage"))
            if config.runtime is None
            else config.runtime
        )
        self._provenance = ProvenanceRecorder(self._runtime)
        self._pipeline: Pipeline | None = None
        self._backend: ExecutionBackend | None = self._parsing.backend
        self._owns_backend = self._backend is None
        self._lock = asyncio.Lock()
        self._loop_lock = threading.Lock()
        self._owner_loop: asyncio.AbstractEventLoop | None = None
        self._lifecycle = asyncio.Condition()
        self._active_operations = 0
        self._close_task: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def runtime(self) -> XAIRuntime:
        """The agxai runtime that records summary lineage."""
        return self._runtime

    @property
    def sink(self) -> EventSink:
        """The sink that receives summarization events."""
        return self._sink

    @property
    def policy(self) -> PreservationPolicy:
        """The preservation policy in effect."""
        return self._policy

    async def prepare(self) -> None:
        """Load parsing resources, such as tree-sitter grammars, now.

        `summarize` loads them on first use. Call `prepare` at start-up to
        detect unavailable parsing resources before processing requests.

        Raises:
            ConfigurationError: If parsing resources cannot be loaded.
        """
        async with self._operation():
            await self._ensure_pipeline()

    async def summarize(self, request: SummarizationRequest) -> SummarizationResult:
        """Summarize the request's history if the trigger fires.

        Args:
            request: History, provenance scope and additional exact protections.

        Returns:
            The complete history and an event when it was rewritten.

        Raises:
            ContextSageError: If the summarizer is closed or safe reduction fails.
        """
        if not isinstance(request, SummarizationRequest):
            raise ConfigurationError("request must be a SummarizationRequest")
        async with self._operation():
            return await self._summarize_request(request)

    async def _summarize_request(self, request: SummarizationRequest) -> SummarizationResult:
        history = list(request.messages)
        thread_id, graph_id = request.thread_id, request.graph_id
        requested = (*self._protected_texts, *request.protected_texts)
        if any(not any(text in message.content for message in history) for text in requested):
            raise ConfigurationError("each protected text must occur in the input history")
        exact = tuple(
            dict.fromkeys(
                [
                    *requested,
                    *(
                        message.content[span.start : span.end]
                        for message in history
                        for span in message.protected_spans
                    ),
                    *(
                        text
                        for message in history
                        if message.lineage is not None
                        for text in message.lineage.protected_texts
                    ),
                ]
            )
        )
        started = time.perf_counter()
        with _tracer.start_as_current_span("contextsage.summarize") as span:
            tokens = await self._counter.count(history)
            decision = self._trigger.evaluate(tokens=tokens, messages=len(history))
            force = decision is not None and not self._overflow_trigger
            available = self._budget.available_tokens
            overflow = tokens > available
            if decision is None and overflow:
                decision = Decision(
                    f"{tokens} tokens exceed the {available}-token input budget",
                    tokens - available,
                )
            span.set_attribute("contextsage.triggered", decision is not None)
            if decision is None:
                return SummarizationResult(tuple(history), None)
            prepared = await self._analyze(history, exact)
            outcome = await self._summarize(prepared, exact, force=force, overflow=overflow)
            if outcome is None:
                return SummarizationResult(tuple(history), None)
            event = await self._event(
                history, tokens, decision, prepared, outcome, thread_id, started
            )
            span.set_attribute("contextsage.validation_status", event.validation_status)
            span.set_attribute("contextsage.recovery_status", event.recovery_status)
            span.set_attribute("contextsage.strategy", event.strategy)
            span.set_attribute("contextsage.model_calls", event.model_calls)
            span.set_attribute("contextsage.reduction_passes", event.reduction_passes)
            span.set_attribute("contextsage.max_request_tokens", event.max_request_tokens)
            with _tracer.start_as_current_span("contextsage.provenance"):
                for record in outcome.result.records:
                    if not record.source_ids:
                        continue
                    await self._provenance.record(
                        source_ids=record.source_ids,
                        summary_id=record.summary_id,
                        thread_id=thread_id,
                        graph_id=graph_id,
                        metadata=event.as_dict(),
                    )
            await deliver(self._sink, event)
            return SummarizationResult(tuple(outcome.messages), event)

    async def lineage(self, request: LineageQuery) -> tuple[ProvenanceLink, ...]:
        """Return the provenance of a summary, nearest links first.

        Walks back from the summary through every earlier summary it replaced
        to the original messages.

        Args:
            request: Summary ID, and the thread and graph passed to `summarize`.

        Returns:
            The ``derived_from`` links, each from a source to what it became.
        """
        if not isinstance(request, LineageQuery):
            raise ConfigurationError("request must be a LineageQuery")
        async with self._operation():
            return await self._provenance.lineage(
                request.summary_id, request.thread_id, request.graph_id
            )

    async def delete_lineage(self, request: LineageDeletion) -> int:
        """Delete the provenance recorded for a conversation thread.

        Use it when a conversation is erased, for example to honor a
        retention policy or a deletion request. Only links ContextSage
        recorded for that thread of that graph are removed; other threads,
        other graphs and agxai run records of the agent itself are kept.

        Args:
            request: The thread and graph passed to `summarize`.

        Returns:
            The number of records the ``ProvenanceStore`` removed.
        """
        if not isinstance(request, LineageDeletion):
            raise ConfigurationError("request must be a LineageDeletion")
        async with self._operation():
            return await self._provenance.delete(request.thread_id, request.graph_id)

    async def aclose(self) -> None:
        """Flush the sink and release what the summarizer created.

        The default sink, worker thread and agxai runtime are closed; a sink,
        backend or runtime you passed in is flushed at most, never closed.
        Rejects new operations and waits for existing operations before
        releasing resources. Concurrent calls share the same close operation.
        """
        loop = asyncio.get_running_loop()
        with self._loop_lock:
            owner = self._owner_loop
            if owner is None:
                self._owner_loop = loop
                owner = loop
        if owner is not loop:
            if self._close_task is not None and self._close_task.done():
                self._close_task.result()
                return
            if not owner.is_running():
                raise ContextSageError("close the summarizer before its owning event loop stops")
            future = asyncio.run_coroutine_threadsafe(self.aclose(), owner)
            await asyncio.wrap_future(future)
            return
        async with self._lifecycle:
            if self._close_task is None:
                self._closed = True
                self._close_task = asyncio.create_task(self._close_after_operations())
            task = self._close_task
        await asyncio.shield(task)

    @asynccontextmanager
    async def _operation(self) -> AsyncGenerator[None]:
        loop = asyncio.get_running_loop()
        with self._loop_lock:
            if self._owner_loop is None:
                self._owner_loop = loop
            elif self._owner_loop is not loop:
                raise ContextSageError(
                    "the summarizer belongs to another event loop; use a separate instance"
                )
        async with self._lifecycle:
            if self._closed:
                raise ContextSageError("the summarizer is closed")
            self._active_operations += 1
        try:
            yield
        finally:
            async with self._lifecycle:
                self._active_operations -= 1
                if self._active_operations == 0:
                    self._lifecycle.notify_all()

    async def _close_after_operations(self) -> None:
        async with self._lifecycle:
            await self._lifecycle.wait_for(lambda: self._active_operations == 0)
        steps = [self._sink.close() if self._owns_sink else self._sink.flush()]
        if self._owns_backend and self._backend is not None:
            steps.append(self._backend.shutdown())
        if self._owns_runtime:
            steps.append(self._runtime.close())
        results = await asyncio.gather(*steps, return_exceptions=True)
        for result in results:
            if isinstance(result, asyncio.CancelledError):
                raise result
        errors = [result for result in results if isinstance(result, Exception)]
        if errors:
            raise ExceptionGroup("contextsage could not close cleanly", errors)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    # -- steps ---------------------------------------------------------------

    async def _ensure_pipeline(self) -> tuple[Pipeline, ExecutionBackend]:
        async with self._lock:
            if self._backend is None:
                # One worker keeps every parse on the same worker event loop.
                self._backend = ThreadExecutionBackend(max_workers=1)
            if self._pipeline is None:
                options = self._parsing
                await options.prepare()
                options = replace(options, backend=self._backend)
                decomposer = Decomposer(
                    await options.build_parser(),
                    options.build_engine(),
                    self._patterns,
                    max_concurrency=options.max_concurrency,
                )
                self._pipeline = Pipeline(decomposer, self._policy)
            return self._pipeline, self._backend

    async def _analyze(self, history: list[Message], protected_texts: Sequence[str]) -> Prepared:
        pipeline, _ = await self._ensure_pipeline()
        protected = {
            index
            for index, message in enumerate(history)
            if message.protected_spans or any(text in message.content for text in protected_texts)
        }
        source = [
            (
                replace(message, rewritable=False)
                if index in protected and message.rewritable
                else message
            )
            for index, message in enumerate(history)
        ]
        with _tracer.start_as_current_span("contextsage.analyze"):
            try:
                prepared = await pipeline.prepare(source)
            except asyncio.CancelledError:
                raise
            except ContextSageError:
                raise
            except Exception as error:
                raise ReductionError("history analysis failed; no content was discarded") from error
        if len(prepared.messages) != len(history):
            raise ReductionError("history analysis changed the number of source messages")
        messages = list(prepared.messages)
        unparsed = {
            unit.message_index for unit in prepared.analysis.units if unit.kind == Kind.UNPARSED
        }
        for index in protected:
            if messages[index].content != history[index].content:
                raise ReductionError("history analysis changed explicitly protected text")
            messages[index] = (
                replace(history[index], rewritable=False) if index in unparsed else history[index]
            )
        return replace(prepared, messages=messages)

    async def _summarize(
        self,
        prepared: Prepared,
        protected_texts: Sequence[str],
        *,
        force: bool,
        overflow: bool,
    ) -> _Outcome | None:
        messages = prepared.messages
        leading = 0
        while leading < len(messages) and messages[leading].role == "system":
            leading += 1
        cut = await cutoff(messages[leading:], self._keep, self._counter)
        runner = ReductionRunner(
            messages=messages,
            units=prepared.analysis.units,
            facts=prepared.analysis.facts,
            protected_texts=protected_texts,
            model=self._model,
            target_counter=self._counter,
            summary_counter=self._summary_counter,
            target_budget=self._target_budget,
            summary_budget=self._summary_budget,
            strategy=self._strategy,
            prompt=self._prompt,
            keep_from=leading + cut,
            adaptive_keep=self._adaptive_keep and overflow,
            max_chunk_tokens=self._max_chunk_tokens,
            max_model_calls=self._max_model_calls,
            max_concurrency=self._max_concurrency,
            model_slots=self._model_slots,
            propagate_errors=self._propagate,
        )
        with _tracer.start_as_current_span("contextsage.summary_model"):
            result = await runner.run(force=force and (cut > 0 or overflow))
        rewritten = list(result.messages)
        records = list(result.records)
        for index, message in enumerate(rewritten):
            if message.lineage is None or message.lineage.summary_id:
                continue
            summary_id = new_summary_id()
            rewritten[index] = replace(
                stamp(
                    message,
                    summary_id=summary_id,
                    generation=1,
                    source_summary_ids=(),
                    facts=prepared.analysis.facts,
                    protected_texts=protected_texts,
                ),
                group_id=message.group_id,
            )
            records.append(
                ReductionRecord(summary_id, tuple(message.id for message in messages if message.id))
            )
        if await self._counter.count(rewritten) > self._target_budget.available_tokens:
            raise ReductionError("the final history exceeds the configured model budget")
        result = replace(result, messages=tuple(rewritten), records=tuple(records))
        if not prepared.compacted_units and not records and rewritten == messages:
            return None
        recorded = {record.summary_id for record in records}
        summary = next(
            (message for message in rewritten if message.id is not None and message.id in recorded),
            None,
        )
        validation_status: ValidationStatus = (
            "failed_recovered" if result.facts_restated else "passed"
        )
        recovery_status: RecoveryStatus = (
            "restated_facts" if result.facts_restated else "none_needed"
        )
        return _Outcome(
            messages=rewritten,
            summary_id=summary.id if summary is not None else None,
            generation=summary.lineage.generation if summary and summary.lineage else 0,
            validation_status=validation_status,
            recovery_status=recovery_status,
            result=result,
        )

    async def _event(
        self,
        history: list[Message],
        tokens: int,
        decision: Decision,
        prepared: Prepared,
        outcome: _Outcome,
        thread_id: str | None,
        started: float,
    ) -> SummarizationEvent:
        output_tokens = await self._counter.count(outcome.messages)
        analysis = prepared.analysis
        original_rewritable = {
            id(message)
            for message in prepared.messages
            if message.rewritable and message.role != "system"
        }
        return SummarizationEvent(
            summary_id=outcome.summary_id,
            generation=outcome.generation,
            thread_id=thread_id,
            trigger_reason=decision.reason,
            input_messages=len(history),
            input_tokens=tokens,
            available_tokens=self._budget.available_tokens,
            overflow_tokens=decision.overflow_tokens,
            prepared_tokens=(
                await self._counter.count(prepared.messages) if prepared.compacted_units else tokens
            ),
            output_messages=len(outcome.messages),
            output_tokens=output_tokens,
            compression_ratio=output_tokens / tokens if tokens else 0.0,
            compacted_units=prepared.compacted_units,
            must_preserve_units=analysis.must_preserve_count,
            must_preserve_facts=len(analysis.facts),
            content_kinds=analysis.kind_counts(),
            validation_status=outcome.validation_status,
            recovery_status=outcome.recovery_status,
            policy=self._policy.name,
            latency_ms=(time.perf_counter() - started) * 1000,
            strategy=self._strategy.name,
            model_calls=outcome.result.model_calls,
            reduction_passes=outcome.result.passes,
            source_chunks=outcome.result.chunks,
            max_request_tokens=outcome.result.max_request_tokens,
            early_stopped=bool(outcome.result.model_calls)
            and any(id(message) in original_rewritable for message in outcome.messages),
        )
