"""Validated configuration and request objects for ContextSage."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from agxai import XAIRuntime
from parsefabric import LanguageModel

from contextsage._pipeline.budget import Budget, Trigger, resolve_keep
from contextsage._pipeline.signals import DEFAULT_IDENTIFIER_PATTERNS
from contextsage._pipeline.summary import DEFAULT_SUMMARY_PROMPT
from contextsage.contracts import EventSink, PreservationPolicy, TokenCounter
from contextsage.errors import ConfigurationError
from contextsage.messages import Message
from contextsage.parsing import ParsingOptions
from contextsage.policies import BalancedPolicy
from contextsage.reduction import ModelBudget, ReductionStrategy, SequentialReduction

__all__ = [
    "AnalysisConfig",
    "BudgetConfig",
    "ContextSageConfig",
    "LineageDeletion",
    "LineageQuery",
    "ReductionConfig",
    "SummarizationRequest",
]

type ContextSize = tuple[str, int | float]
type TriggerSpec = (
    ContextSize | Mapping[str, int | float] | Sequence[ContextSize | Mapping[str, int | float]]
)


def _instance[T](value: object, expected: type[T], name: str) -> T:
    if not isinstance(value, expected):
        raise ConfigurationError(
            f"{name} must be a {expected.__module__.split('.')[0]}.{expected.__name__}"
        )
    return value


def _positive(value: object, name: str, *, optional: bool = False) -> None:
    if value is None and optional:
        return
    if type(value) is not int or value <= 0:
        raise ConfigurationError(
            f"{name} must be a positive integer" + (" or None" if optional else "")
        )


def _texts(value: object, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ConfigurationError(f"{name} must be a sequence of nonempty strings")
    if not all(isinstance(text, str) and text for text in value):
        raise ConfigurationError(f"{name} must be a sequence of nonempty strings")
    return tuple(dict.fromkeys(value))


def _identifier(value: object, name: str, *, required: bool = False) -> None:
    if value is None and not required:
        return
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(
            f"{name} must be a nonempty string" + ("" if required else " or None")
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class BudgetConfig:
    """The target and summary model budgets and their respective token counters.

    Both counters must reflect the actual models. Account for tool definitions,
    provider framing, reserved output, and any uncounted prompts in each budget.
    """

    target: ModelBudget
    summary: ModelBudget
    target_counter: TokenCounter
    summary_counter: TokenCounter

    def __post_init__(self) -> None:
        _instance(self.target, ModelBudget, "target")
        _instance(self.summary, ModelBudget, "summary")
        _instance(self.target_counter, TokenCounter, "target_counter")
        _instance(self.summary_counter, TokenCounter, "summary_counter")


@dataclass(frozen=True, slots=True, kw_only=True)
class ReductionConfig:
    """Trigger, retention, strategy, protection and work limits for reduction."""

    trigger: TriggerSpec | None = None
    keep: ContextSize | None = None
    adaptive_keep: bool | None = None
    strategy: ReductionStrategy = field(default_factory=SequentialReduction)
    max_chunk_tokens: int | None = None
    max_model_calls: int = 1024
    max_concurrency: int = 1
    protected_texts: Sequence[str] = ()
    summary_prompt: str = DEFAULT_SUMMARY_PROMPT

    def __post_init__(self) -> None:
        if isinstance(self.trigger, Mapping):
            object.__setattr__(self, "trigger", MappingProxyType(dict(self.trigger)))
        elif isinstance(self.trigger, (list, tuple)):
            object.__setattr__(
                self,
                "trigger",
                tuple(
                    MappingProxyType(dict(item)) if isinstance(item, Mapping) else item
                    for item in self.trigger
                ),
            )
        Trigger(self.trigger, Budget(1, 0, 0, 0))
        if self.keep is not None:
            resolve_keep(self.keep, 1)
        if self.adaptive_keep is not None and not isinstance(self.adaptive_keep, bool):
            raise ConfigurationError("adaptive_keep must be a bool or None")
        _instance(self.strategy, ReductionStrategy, "strategy")
        _positive(self.max_chunk_tokens, "max_chunk_tokens", optional=True)
        _positive(self.max_model_calls, "max_model_calls")
        _positive(self.max_concurrency, "max_concurrency")
        object.__setattr__(self, "protected_texts", _texts(self.protected_texts, "protected_texts"))
        if not isinstance(self.summary_prompt, str) or "{messages}" not in self.summary_prompt:
            raise ConfigurationError("summary_prompt must contain a {messages} placeholder")


@dataclass(frozen=True, slots=True, kw_only=True)
class AnalysisConfig:
    """Parser, preservation policy and identifier recognition for content analysis."""

    policy: PreservationPolicy = field(default_factory=BalancedPolicy)
    parsing: ParsingOptions = field(default_factory=ParsingOptions)
    identifier_patterns: Sequence[re.Pattern[str]] = DEFAULT_IDENTIFIER_PATTERNS

    def __post_init__(self) -> None:
        _instance(self.policy, PreservationPolicy, "policy")
        _instance(self.parsing, ParsingOptions, "parsing")
        if isinstance(self.identifier_patterns, (str, bytes)) or not isinstance(
            self.identifier_patterns, Sequence
        ):
            raise ConfigurationError("identifier_patterns must be compiled text regexes")
        patterns = tuple(self.identifier_patterns)
        if not all(
            isinstance(pattern, re.Pattern) and isinstance(pattern.pattern, str)
            for pattern in patterns
        ):
            raise ConfigurationError("identifier_patterns must be compiled text regexes")
        object.__setattr__(self, "identifier_patterns", patterns)


@dataclass(frozen=True, slots=True, kw_only=True)
class ContextSageConfig:
    """Long-lived model, budget, analysis, reduction and observability configuration."""

    model: LanguageModel
    budget: BudgetConfig
    reduction: ReductionConfig = field(default_factory=ReductionConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    sink: EventSink | None = None
    runtime: XAIRuntime | None = None
    propagate_errors: Sequence[type[BaseException]] = ()

    def __post_init__(self) -> None:
        _instance(self.model, LanguageModel, "model")
        _instance(self.budget, BudgetConfig, "budget")
        _instance(self.reduction, ReductionConfig, "reduction")
        _instance(self.analysis, AnalysisConfig, "analysis")
        if self.sink is not None:
            _instance(self.sink, EventSink, "sink")
        if self.runtime is not None:
            _instance(self.runtime, XAIRuntime, "runtime")
        if (
            isinstance(self.propagate_errors, type)
            or not isinstance(self.propagate_errors, Sequence)
            or not all(
                isinstance(error, type) and issubclass(error, BaseException)
                for error in self.propagate_errors
            )
        ):
            raise ConfigurationError("propagate_errors must be a sequence of exception types")
        object.__setattr__(self, "propagate_errors", tuple(self.propagate_errors))


@dataclass(frozen=True, slots=True, kw_only=True)
class SummarizationRequest:
    """One history and its per-invocation provenance scope and exact protections.

    Lineage is recorded only when ``thread_id`` is set; it is scoped to
    ``graph_id``, or the runtime's graph when omitted, and that thread.
    """

    messages: Sequence[Message]
    thread_id: str | None = None
    graph_id: str | None = None
    protected_texts: Sequence[str] = ()

    def __post_init__(self) -> None:
        if isinstance(self.messages, (str, bytes)) or not isinstance(self.messages, Sequence):
            raise ConfigurationError("messages must be a sequence of contextsage.Message objects")
        messages = tuple(self.messages)
        if not all(isinstance(message, Message) for message in messages):
            raise ConfigurationError("messages must be contextsage.Message objects")
        ids = [message.id for message in messages if message.id is not None]
        if len(set(ids)) != len(ids):
            raise ConfigurationError("message IDs must be unique within a history")
        _identifier(self.thread_id, "thread_id")
        _identifier(self.graph_id, "graph_id")
        object.__setattr__(self, "messages", messages)
        object.__setattr__(self, "protected_texts", _texts(self.protected_texts, "protected_texts"))


@dataclass(frozen=True, slots=True, kw_only=True)
class LineageQuery:
    """Identify a summary and the graph and thread it was recorded under.

    ``graph_id`` defaults to the runtime's graph, as in `SummarizationRequest`.
    """

    summary_id: str
    thread_id: str
    graph_id: str | None = None

    def __post_init__(self) -> None:
        _identifier(self.summary_id, "summary_id", required=True)
        _identifier(self.thread_id, "thread_id", required=True)
        _identifier(self.graph_id, "graph_id")


@dataclass(frozen=True, slots=True, kw_only=True)
class LineageDeletion:
    """Identify the graph and thread whose stored lineage should be removed.

    ``graph_id`` defaults to the runtime's graph, as in `SummarizationRequest`.
    """

    thread_id: str
    graph_id: str | None = None

    def __post_init__(self) -> None:
        _identifier(self.thread_id, "thread_id", required=True)
        _identifier(self.graph_id, "graph_id")
