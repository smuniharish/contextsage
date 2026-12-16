"""ContextSage: information-aware context summarization for AI agents.

ContextSage parses heterogeneous agent context with parsefabric, keeps what
matters, compacts what is repetitive, has a language model write the summary,
checks selected facts and tool relationships, and records provenance with agxai.
It is framework-agnostic: use `ContextSummarizer` directly, adapt any
framework with a `FrameworkAdapter`, or use an integration such as
``contextsage.integrations.langchain``.

    from contextsage import ContextSummarizer
"""

import logging
from importlib.metadata import PackageNotFoundError, version

from contextsage._pipeline.signals import DEFAULT_IDENTIFIER_PATTERNS
from contextsage._pipeline.summary import DEFAULT_SUMMARY_PROMPT
from contextsage.config import (
    AnalysisConfig,
    BudgetConfig,
    ContextSageConfig,
    LineageDeletion,
    LineageQuery,
    ReductionConfig,
    SummarizationRequest,
)
from contextsage.contracts import (
    EventSink,
    FrameworkAdapter,
    JSONCompaction,
    PreservationPolicy,
    PreservationThresholds,
    TokenCounter,
)
from contextsage.engine import ContextSummarizer, SummarizationResult
from contextsage.errors import ConfigurationError, ContextSageError, ReductionError
from contextsage.events import RecoveryStatus, SummarizationEvent, ValidationStatus
from contextsage.messages import Fact, Message, ProtectedSpan, Role, SummaryLineage, ToolCall
from contextsage.parsing import ParsingOptions, default_patterns
from contextsage.policies import BalancedPolicy, MaximumCompressionPolicy, MaximumPreservationPolicy
from contextsage.reduction import (
    GroupAssignment,
    GroupedReduction,
    GroupedReductionConfig,
    GroupingPolicy,
    HierarchicalReduction,
    MessageGrouping,
    ModelBudget,
    ReductionChunk,
    ReductionPlan,
    ReductionStrategy,
    SequentialReduction,
    SourceRange,
)
from contextsage.sinks import CompositeEventSink, LoggingEventSink, OpenTelemetryEventSink
from contextsage.tokens import TokenizerTokenCounter, TokenizerTokenCounterConfig

try:
    __version__ = version("contextsage")
except PackageNotFoundError:  # pragma: no cover - only when imported from a source tree
    __version__ = "0.0.0"

# A library must not configure logging; the application decides where records go.
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "DEFAULT_IDENTIFIER_PATTERNS",
    "DEFAULT_SUMMARY_PROMPT",
    "AnalysisConfig",
    "BalancedPolicy",
    "BudgetConfig",
    "CompositeEventSink",
    "ConfigurationError",
    "ContextSageConfig",
    "ContextSageError",
    "ContextSummarizer",
    "EventSink",
    "Fact",
    "FrameworkAdapter",
    "GroupAssignment",
    "GroupedReduction",
    "GroupedReductionConfig",
    "GroupingPolicy",
    "HierarchicalReduction",
    "JSONCompaction",
    "LineageDeletion",
    "LineageQuery",
    "LoggingEventSink",
    "MaximumCompressionPolicy",
    "MaximumPreservationPolicy",
    "Message",
    "MessageGrouping",
    "ModelBudget",
    "OpenTelemetryEventSink",
    "ParsingOptions",
    "PreservationPolicy",
    "PreservationThresholds",
    "ProtectedSpan",
    "RecoveryStatus",
    "ReductionChunk",
    "ReductionConfig",
    "ReductionError",
    "ReductionPlan",
    "ReductionStrategy",
    "Role",
    "SequentialReduction",
    "SourceRange",
    "SummarizationEvent",
    "SummarizationRequest",
    "SummarizationResult",
    "SummaryLineage",
    "TokenCounter",
    "TokenizerTokenCounter",
    "TokenizerTokenCounterConfig",
    "ToolCall",
    "ValidationStatus",
    "__version__",
    "default_patterns",
]
