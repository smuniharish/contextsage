"""`ContextSummarizer`: framework-agnostic, information-aware summarization."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Self

from agxai import XAIRuntime
from opentelemetry import trace
from parsefabric import LanguageModel
from parsefabric.execution import ThreadExecutionBackend

from contextsage._pipeline.budget import (
    Budget,
    Decision,
    Trigger,
    resolve_keep,
)
from contextsage._pipeline.decomposition import Decomposer
from contextsage._pipeline.lineage import new_summary_id, stamp
from contextsage._pipeline.pipeline import Pipeline
from contextsage._pipeline.provenance import ProvenanceRecorder
from contextsage._pipeline.reduction import ReductionRecord, ReductionResult, ReductionRunner
from contextsage._pipeline.signals import DEFAULT_IDENTIFIER_PATTERNS
from contextsage._pipeline.summary import DEFAULT_SUMMARY_PROMPT
from contextsage._pipeline.window import cutoff
from contextsage.contracts import EventSink, PreservationPolicy, TokenCounter
from contextsage.errors import ConfigurationError, ContextSageError, ReductionError
from contextsage.events import SummarizationEvent
from contextsage.messages import Message
from contextsage.parsing import ParsingOptions
from contextsage.policies import BalancedPolicy
from contextsage.provenance import create_agxai_runtime
from contextsage.reduction import ModelBudget, ReductionStrategy, SequentialReduction
from contextsage.sinks import LoggingEventSink, deliver
from contextsage.tokens import TokenizerTokenCounter

if TYPE_CHECKING:
    from types import TracebackType

    from agxai import ProvenanceLink
    from parsefabric.execution import ExecutionBackend

    from contextsage._pipeline.models import Prepared
    from contextsage.events import RecoveryStatus, ValidationStatus

__all__ = ["ContextSummarizer", "SummarizationResult"]

logger = logging.getLogger("contextsage")
_tracer = trace.get_tracer("contextsage")

type ContextSize = tuple[str, int | float]
type TriggerSpec = ContextSize | dict[str, int | float] | list[ContextSize | dict[str, int | float]]


@dataclass(frozen=True, slots=True)
class SummarizationResult:
    """The rewritten history and the event describing the rewrite.

    Attributes:
        messages: The history to use from now on. It replaces the whole input
            history, including any leading system messages, which are kept.
        event: Counts, ratios and statuses of the rewrite.
    """

    messages: tuple[Message, ...]
    event: SummarizationEvent


@dataclass(frozen=True, slots=True)
class _Outcome:
    messages: list[Message]
    summary_id: str | None
    generation: int
    validation_status: ValidationStatus
    recovery_status: RecoveryStatus
    result: ReductionResult


def _positive_or_none(value: object, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigurationError(f"{name} must be a positive integer or None")
    return value


def _positive(value: object, name: str) -> int:
    result = _positive_or_none(value, name)
    if result is None:
        raise ConfigurationError(f"{name} must be a positive integer")
    return result


def _protected_texts(value: object, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ConfigurationError(f"{name} must be a sequence of nonempty strings")
    if not all(isinstance(text, str) and text for text in value):
        raise ConfigurationError(f"{name} must be a sequence of nonempty strings")
    return tuple(dict.fromkeys(value))


def _instance[T](value: object, expected: type[T], name: str) -> T:
    if not isinstance(value, expected):
        raise ConfigurationError(
            f"{name} must be a {expected.__module__.split('.')[0]}.{expected.__name__}"
        )
    return value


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

    Example:
        ```python
        from contextsage import ContextSummarizer, ModelBudget

        budget = ModelBudget(128_000)
        async with ContextSummarizer(
            model, target_budget=budget, summary_budget=budget
        ) as summarizer:
            result = await summarizer.summarize(history, thread_id="thread-1")
            if result is not None:
                history = list(result.messages)
        ```

    Args:
        model: The parsefabric ``LanguageModel`` that writes summaries.
        trigger: When to summarize: ``("tokens", n)``, ``("messages", n)``,
            ``("fraction", f)``, a clause such as
            ``{"tokens": 4000, "messages": 10}`` whose conditions must all
            hold, or a list in which any item may hold. ``None`` (the default)
            summarizes when the history no longer fits the target budget.
            Actual overflow is handled even if another trigger has not fired.
        keep: Recent history to keep verbatim as ``("messages", n)``,
            ``("tokens", n)`` or ``("fraction", f)``. When omitted, up to 20
            recent messages are kept and the window may shrink on overflow.
        adaptive_keep: Allow the configured keep window to shrink on overflow.
            Defaults to true only when ``keep`` is omitted.
        policy: How readily content is compacted. Defaults to
            `contextsage.BalancedPolicy`.
        target_budget: The actual downstream model's input or context budget.
        maximum_context_tokens: A combined target-model context window, as an
            alternative to ``target_budget``.
        reserved_output_tokens: Tokens kept free for the model's response.
        safety_margin: Fraction of the context window held back as a buffer.
        summarization_overhead_tokens: Input overhead outside the counted
            history, such as provider framing and tool schemas.
        summary_budget: The summary model's own input or context budget,
            required before a summary call unless ``same_model_budget`` is set.
        same_model_budget: Explicitly use the target budget for the summary
            model as well.
        token_counter: Counts the tokens of messages. Defaults to
            `contextsage.TokenizerTokenCounter`.
        summary_token_counter: Counts the summary model's complete requests.
            Defaults to ``token_counter``.
        strategy: Reduction strategy; defaults to `SequentialReduction`.
        max_chunk_tokens: Optional maximum tokens in a source chunk.
        max_model_calls: Maximum summary-model calls per reduction.
        max_concurrency: Maximum concurrent model calls per reduction.
        protected_texts: Exact strings that must remain in the history.
        identifier_patterns: Regular expressions for identifiers that must
            survive summarization. Replaces
            `contextsage.DEFAULT_IDENTIFIER_PATTERNS`; pass
            ``[*DEFAULT_IDENTIFIER_PATTERNS, re.compile(...)]`` to extend them.
        validation_enabled: Verify the rewritten history and restate missing
            facts.
        summary_prompt: Prompt for the summary model, with a ``{messages}``
            placeholder for the transcript being summarized.
        parsing: How message text is parsed; see `contextsage.ParsingOptions`.
        sink: Receives a `contextsage.SummarizationEvent` for each rewrite.
            Defaults to `contextsage.LoggingEventSink`.
        runtime: The agxai runtime whose ``ProvenanceStore`` and identity
            record summary lineage. Build one with
            `contextsage.create_agxai_runtime`. Defaults to a runtime with an
            in-memory store, which keeps links until the process exits.
        propagate_errors: Summary-model exception types to re-raise unchanged,
            such as a framework's control-flow exceptions.

    Raises:
        ConfigurationError: If an argument is invalid.
    """

    def __init__(
        self,
        model: LanguageModel,
        *,
        trigger: TriggerSpec | None = None,
        keep: ContextSize | None = None,
        adaptive_keep: bool | None = None,
        policy: PreservationPolicy | None = None,
        target_budget: ModelBudget | None = None,
        maximum_context_tokens: int | None = None,
        reserved_output_tokens: int = 4_000,
        safety_margin: float = 0.10,
        summarization_overhead_tokens: int = 2_000,
        summary_budget: ModelBudget | None = None,
        same_model_budget: bool = False,
        token_counter: TokenCounter | None = None,
        summary_token_counter: TokenCounter | None = None,
        strategy: ReductionStrategy | None = None,
        max_chunk_tokens: int | None = None,
        max_model_calls: int = 1024,
        max_concurrency: int = 1,
        protected_texts: Sequence[str] = (),
        identifier_patterns: Sequence[re.Pattern[str]] | None = None,
        validation_enabled: bool = True,
        summary_prompt: str = DEFAULT_SUMMARY_PROMPT,
        parsing: ParsingOptions | None = None,
        sink: EventSink | None = None,
        runtime: XAIRuntime | None = None,
        propagate_errors: Sequence[type[BaseException]] = (),
    ) -> None:
        self._model = _instance(model, LanguageModel, "model")
        self._policy = (
            BalancedPolicy() if policy is None else _instance(policy, PreservationPolicy, "policy")
        )
        self._counter = (
            TokenizerTokenCounter()
            if token_counter is None
            else _instance(token_counter, TokenCounter, "token_counter")
        )
        self._summary_counter = (
            self._counter
            if summary_token_counter is None
            else _instance(summary_token_counter, TokenCounter, "summary_token_counter")
        )
        self._strategy = (
            SequentialReduction()
            if strategy is None
            else _instance(strategy, ReductionStrategy, "strategy")
        )
        self._max_chunk_tokens = _positive_or_none(max_chunk_tokens, "max_chunk_tokens")
        self._max_model_calls = _positive(max_model_calls, "max_model_calls")
        self._max_concurrency = _positive(max_concurrency, "max_concurrency")
        self._protected_texts = _protected_texts(protected_texts, "protected_texts")
        self._parsing = (
            ParsingOptions() if parsing is None else _instance(parsing, ParsingOptions, "parsing")
        )
        if sink is not None:
            _instance(sink, EventSink, "sink")
        if runtime is not None:
            _instance(runtime, XAIRuntime, "runtime")
        if not isinstance(summary_prompt, str) or "{messages}" not in summary_prompt:
            raise ConfigurationError("summary_prompt must contain a {messages} placeholder")
        self._prompt = summary_prompt
        patterns = (
            DEFAULT_IDENTIFIER_PATTERNS
            if identifier_patterns is None
            else tuple(identifier_patterns)
        )
        if not all(
            isinstance(pattern, re.Pattern) and isinstance(pattern.pattern, str)
            for pattern in patterns
        ):
            raise ConfigurationError("identifier_patterns must be compiled text regexes")
        self._patterns = patterns
        if isinstance(propagate_errors, type) or not all(
            isinstance(error, type) and issubclass(error, BaseException)
            for error in propagate_errors
        ):
            raise ConfigurationError("propagate_errors must be a sequence of exception types")
        self._propagate = tuple(propagate_errors)
        if not isinstance(validation_enabled, bool):
            raise ConfigurationError("validation_enabled must be a bool")
        self._validation_enabled = validation_enabled
        if target_budget is not None and maximum_context_tokens is not None:
            raise ConfigurationError("specify target_budget or maximum_context_tokens, not both")
        if target_budget is None:
            if maximum_context_tokens is None:
                raise ConfigurationError("target_budget or maximum_context_tokens is required")
            target_budget = ModelBudget(
                maximum_context_tokens,
                kind="context",
                reserved_output_tokens=reserved_output_tokens,
                overhead_tokens=summarization_overhead_tokens,
                safety_margin=safety_margin,
            )
        else:
            target_budget = _instance(target_budget, ModelBudget, "target_budget")
        if not isinstance(same_model_budget, bool):
            raise ConfigurationError("same_model_budget must be a bool")
        if same_model_budget and summary_budget is not None:
            raise ConfigurationError("specify summary_budget or same_model_budget, not both")
        self._target_budget = target_budget
        self._summary_budget = (
            target_budget
            if same_model_budget
            else None
            if summary_budget is None
            else _instance(summary_budget, ModelBudget, "summary_budget")
        )
        if adaptive_keep is not None and not isinstance(adaptive_keep, bool):
            raise ConfigurationError("adaptive_keep must be a bool or None")
        self._adaptive_keep = keep is None if adaptive_keep is None else adaptive_keep
        self._budget = Budget(
            maximum_context_tokens=target_budget.limit,
            reserved_output_tokens=target_budget.reserved_output_tokens,
            safety_margin=target_budget.safety_margin,
            summarization_overhead_tokens=target_budget.overhead_tokens,
        )
        self._keep = resolve_keep(
            keep if keep is not None else ("messages", 20), self._budget.maximum_context_tokens
        )
        self._overflow_trigger = trigger is None
        self._trigger = Trigger(trigger, self._budget)
        self._owns_sink = sink is None
        self._sink = LoggingEventSink() if sink is None else sink
        self._owns_runtime = runtime is None
        self._runtime = create_agxai_runtime() if runtime is None else runtime
        self._provenance = ProvenanceRecorder(self._runtime)
        self._pipeline: Pipeline | None = None
        self._backend: ExecutionBackend | None = self._parsing.backend
        self._owns_backend = self._backend is None
        self._lock = asyncio.Lock()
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

        `summarize` loads them on first use and, if the grammars cannot be
        loaded, continues without code detection. Call `prepare` at start-up
        to fail fast instead.

        Raises:
            ConfigurationError: If parsing resources cannot be loaded.
        """
        await self._ensure_pipeline(strict=True)

    async def summarize(
        self,
        messages: Sequence[Message],
        *,
        thread_id: str | None = None,
        graph_id: str | None = None,
        protected_texts: Sequence[str] = (),
    ) -> SummarizationResult | None:
        """Summarize ``messages`` if the trigger fires.

        Args:
            messages: The full message history, oldest first.
            thread_id: The conversation the history belongs to. Provenance is
                scoped by it, so pass the same value to `lineage`.
            graph_id: The agent graph, recorded with provenance links.
                Defaults to the runtime's ``graph_id``.
            protected_texts: Additional exact strings present in this history
                that must survive reduction.

        Returns:
            The rewritten history, or ``None`` when it is left unchanged.

        Raises:
            TypeError: If an item of ``messages`` is not a `contextsage.Message`.
            ContextSageError: If the summarizer is closed or safe reduction fails.
        """
        if self._closed:
            raise ContextSageError("the summarizer is closed")
        history = list(messages)
        if not all(isinstance(message, Message) for message in history):
            raise TypeError("messages must be contextsage.Message objects")
        requested = (*self._protected_texts, *_protected_texts(protected_texts, "protected_texts"))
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
                return None
            prepared = await self._analyze(history, exact)
            outcome = await self._summarize(prepared, exact, force=force, overflow=overflow)
            if outcome is None:
                return None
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

    async def lineage(
        self, summary_id: str, *, thread_id: str | None = None
    ) -> tuple[ProvenanceLink, ...]:
        """Return the provenance of a summary, nearest links first.

        Walks back from the summary through every earlier summary it replaced
        to the original messages.

        Args:
            summary_id: ID of a summary message, also reported as
                `contextsage.SummarizationEvent.summary_id`.
            thread_id: The thread passed to `summarize`.

        Returns:
            The ``derived_from`` links, each from a source to what it became.
        """
        return await self._provenance.lineage(summary_id, thread_id)

    async def delete_lineage(self, *, thread_id: str | None = None) -> int:
        """Delete the provenance recorded for a conversation thread.

        Use it when a conversation is erased, for example to honor a
        retention policy or a deletion request. Only links ContextSage
        recorded for the thread are removed; agxai run records of the agent
        itself are kept.

        Args:
            thread_id: The thread passed to `summarize`.

        Returns:
            The number of records the ``ProvenanceStore`` removed.
        """
        return await self._provenance.delete(thread_id)

    async def aclose(self) -> None:
        """Flush the sink and release what the summarizer created.

        The default sink, worker thread and agxai runtime are closed; a sink,
        backend or runtime you passed in is flushed at most, never closed.
        Idempotent.
        """
        if self._closed:
            return
        self._closed = True
        steps = [self._sink.close() if self._owns_sink else self._sink.flush()]
        if self._owns_backend and self._backend is not None:
            steps.append(self._backend.shutdown())
        if self._owns_runtime:
            steps.append(self._runtime.close())
        errors = [
            result
            for result in await asyncio.gather(*steps, return_exceptions=True)
            if isinstance(result, Exception)
        ]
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

    async def _ensure_pipeline(self, *, strict: bool) -> tuple[Pipeline, ExecutionBackend]:
        async with self._lock:
            if self._backend is None:
                # One worker keeps every parse on the same worker event loop.
                self._backend = ThreadExecutionBackend(max_workers=1)
            if self._pipeline is None:
                options = self._parsing
                try:
                    await options.prepare()
                except ConfigurationError:
                    if strict:
                        raise
                    logger.warning(
                        "contextsage could not load code-detection grammars; "
                        "continuing without code detection",
                        exc_info=True,
                    )
                    options = replace(options, code_detector=None)
                decomposer = Decomposer(
                    await options.build_parser(),
                    options.build_engine(),
                    self._patterns,
                    max_concurrency=options.max_concurrency,
                )
                self._pipeline = Pipeline(decomposer, self._policy)
            return self._pipeline, self._backend

    async def _analyze(self, history: list[Message], protected_texts: Sequence[str]) -> Prepared:
        pipeline, backend = await self._ensure_pipeline(strict=False)
        protected = {
            index
            for index, message in enumerate(history)
            if message.protected_spans or any(text in message.content for text in protected_texts)
        }
        source = [
            replace(message, rewritable=False)
            if index in protected and message.rewritable
            else message
            for index, message in enumerate(history)
        ]
        with _tracer.start_as_current_span("contextsage.analyze"):
            try:
                prepared = await backend.run(pipeline.prepare, source)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                raise ReductionError("history analysis failed; no content was discarded") from error
        if len(prepared.messages) != len(history):
            raise ReductionError("history analysis changed the number of source messages")
        messages = list(prepared.messages)
        for index in protected:
            if messages[index].content != history[index].content:
                raise ReductionError("history analysis changed explicitly protected text")
            messages[index] = history[index]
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
            validation_enabled=self._validation_enabled,
            max_chunk_tokens=self._max_chunk_tokens,
            max_model_calls=self._max_model_calls,
            max_concurrency=self._max_concurrency,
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
            "disabled"
            if not self._validation_enabled
            else "failed_recovered"
            if result.facts_restated
            else "passed"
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
            prepared_tokens=await self._counter.count(prepared.messages)
            if prepared.compacted_units
            else tokens,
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
