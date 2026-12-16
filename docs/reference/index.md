# API reference

The public API is exported by the `contextsage` package. Internal names and
modules beginning with `_` are implementation details.

This page is generated from the source by `scripts/generate_api_reference.py`.

## Core engine

### `ContextSummarizer` { #contextsage.ContextSummarizer }

```python
class ContextSummarizer:
    def __init__(self, config: ContextSageConfig) -> None: ...
```

Information-aware summarization of an agent's message history.

`summarize` decides whether the history needs summarizing. When it does,
ContextSage parses every message with parsefabric into content units
(prose, JSON, logs, tables, code, stack traces), scores them, decides what
must be preserved, and compacts structured content according to policy.
The summary model processes budgeted chunks; ContextSage verifies selected
facts, exact requirements and tool relationships, restates missing facts,
and records summary lineage in an agxai provenance store. Summaries may
change meaning, so these checks do not prove semantic equivalence.

The engine works with [`contextsage.Message`](#contextsage.Message) objects, so it fits any agent
framework: convert native messages with a [`contextsage.FrameworkAdapter`](#contextsage.FrameworkAdapter),
or use a ready-made integration such as
``contextsage.integrations.langchain``.

**Arguments**

- `config`: Validated model, budget, reduction, analysis and resource settings.

**Raises**

- `ConfigurationError`: If an argument is invalid.

#### `ContextSummarizer.runtime` { #contextsage.ContextSummarizer.runtime }

```python
@property
def runtime(self) -> XAIRuntime: ...
```

The agxai runtime that records summary lineage.

#### `ContextSummarizer.sink` { #contextsage.ContextSummarizer.sink }

```python
@property
def sink(self) -> EventSink: ...
```

The sink that receives summarization events.

#### `ContextSummarizer.policy` { #contextsage.ContextSummarizer.policy }

```python
@property
def policy(self) -> PreservationPolicy: ...
```

The preservation policy in effect.

#### `ContextSummarizer.prepare` { #contextsage.ContextSummarizer.prepare }

```python
async def prepare(self) -> None: ...
```

Load parsing resources, such as tree-sitter grammars, now.

`summarize` loads them on first use. Call `prepare` at start-up to
detect unavailable parsing resources before processing requests.

**Raises**

- `ConfigurationError`: If parsing resources cannot be loaded.

#### `ContextSummarizer.summarize` { #contextsage.ContextSummarizer.summarize }

```python
async def summarize(self, request: SummarizationRequest) -> SummarizationResult: ...
```

Summarize the request's history if the trigger fires.

**Arguments**

- `request`: History, provenance scope and additional exact protections.

**Returns**

The complete history and an event when it was rewritten.

**Raises**

- `ContextSageError`: If the summarizer is closed or safe reduction fails.

#### `ContextSummarizer.lineage` { #contextsage.ContextSummarizer.lineage }

```python
async def lineage(self, request: LineageQuery) -> tuple[ProvenanceLink, ...]: ...
```

Return the provenance of a summary, nearest links first.

Walks back from the summary through every earlier summary it replaced
to the original messages.

**Arguments**

- `request`: Summary ID, and the thread and graph passed to `summarize`.

**Returns**

The ``derived_from`` links, each from a source to what it became.

#### `ContextSummarizer.delete_lineage` { #contextsage.ContextSummarizer.delete_lineage }

```python
async def delete_lineage(self, request: LineageDeletion) -> int: ...
```

Delete the provenance recorded for a conversation thread.

Use it when a conversation is erased, for example to honor a
retention policy or a deletion request. Only links ContextSage
recorded for that thread of that graph are removed; other threads,
other graphs and agxai run records of the agent itself are kept.

**Arguments**

- `request`: The thread and graph passed to `summarize`.

**Returns**

The number of records the ``ProvenanceStore`` removed.

#### `ContextSummarizer.aclose` { #contextsage.ContextSummarizer.aclose }

```python
async def aclose(self) -> None: ...
```

Flush the sink and release what the summarizer created.

The default sink, worker thread and agxai runtime are closed; a sink,
backend or runtime you passed in is flushed at most, never closed.
Rejects new operations and waits for existing operations before
releasing resources. Concurrent calls share the same close operation.

### `SummarizationResult` { #contextsage.SummarizationResult }

```python
@dataclass(frozen=True, slots=True)
class SummarizationResult:
    messages: tuple[Message, ...]
    event: SummarizationEvent | None
```

The rewritten history and the event describing the rewrite.

**Attributes**

- `messages`: The history to use from now on. It replaces the whole input
  history, including any leading system messages, which are kept.
- `event`: Counts, ratios and statuses of the rewrite, or ``None`` when
  no rewrite was needed.

#### `SummarizationResult.changed` { #contextsage.SummarizationResult.changed }

```python
@property
def changed(self) -> bool: ...
```

Whether the input history was rewritten.

## Message model

### `Message` { #contextsage.Message }

```python
@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: str
    id: str | None = None
    name: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    rewritable: bool = True
    lineage: SummaryLineage | None = None
    group_id: str | None = None
    protected_spans: tuple[ProtectedSpan, ...] = ()
    native: object = field(default=None, compare=False, repr=False)
```

One message of an agent's history.

**Attributes**

- `role`: ``"system"``, ``"user"``, ``"assistant"`` or ``"tool"``.
- `content`: The message text. For multimodal content, the text parts.
- `id`: Stable message ID; provenance links refer to it.
- `name`: Optional author name, such as the agent of a multi-agent swarm.
- `tool_calls`: Tool invocations requested by an assistant message.
- `tool_call_id`: For a tool result, the ID of the call it answers.
- `rewritable`: Whether ContextSage may rewrite ``content``. Adapters set
  it to ``False`` for content that is not plain text, such as image
  blocks, so it is never compacted.
- `lineage`: Set on summary messages; see `SummaryLineage`.
- `group_id`: Optional explicit task, source or section group.
- `protected_spans`: Ranges of ``content`` that must be retained exactly.
- `native`: The framework's own message object, for adapters to update
  instead of rebuilding. Ignored by ContextSage and by equality.

**Raises**

- `ConfigurationError`: If ``role`` is unknown or ``content`` is not a string.

#### `Message.is_summary` { #contextsage.Message.is_summary }

```python
@property
def is_summary(self) -> bool: ...
```

Whether the message is a summary of earlier history.

#### `Message.with_content` { #contextsage.Message.with_content }

```python
def with_content(self, content: str) -> Message: ...
```

Return a copy with new ``content``, keeping protected spans intact.

### `ToolCall` { #contextsage.ToolCall }

```python
@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: Mapping[str, object] = field(default_factory=FrozenDict)
```

One tool invocation requested by an assistant message.

The arguments are validated and deep-copied on construction and stored
read-only: nested mappings become read-only dictionaries and lists become
tuples, so neither the caller's input nor the stored value can change the
call after it is created. Use `copy_arguments` for an independent mutable
copy to hand to a framework.

**Attributes**

- `id`: Identifier that the matching tool result refers to.
- `name`: Tool name.
- `arguments`: JSON tool arguments: ``None``, strings, booleans,
  integers, finite floats, and lists, tuples and string-keyed
  mappings of those values, nested at most 256 containers deep.

**Raises**

- `ConfigurationError`: If ``id`` or ``name`` is not a string, or the
  arguments are not a JSON object as described above.

#### `ToolCall.copy_arguments` { #contextsage.ToolCall.copy_arguments }

```python
def copy_arguments(self) -> dict[str, object]: ...
```

Return an independent, mutable, JSON-compatible deep copy of the arguments.

### `Fact` { #contextsage.Fact }

```python
@dataclass(frozen=True, slots=True)
class Fact:
    statement: str
    required: tuple[str, ...]
```

Information a rewritten history must still contain.

**Attributes**

- `statement`: The text restated verbatim if the fact goes missing.
- `required`: Strings that must all appear in a single message, as whole
  words and ignoring case, whitespace and apostrophe style, for the
  fact to count as preserved.

### `ProtectedSpan` { #contextsage.ProtectedSpan }

```python
@dataclass(frozen=True, slots=True)
class ProtectedSpan:
    start: int
    end: int
```

A half-open range of message text that must survive exactly.

The start and end are zero-based character offsets, not byte offsets.

### `SummaryLineage` { #contextsage.SummaryLineage }

```python
@dataclass(frozen=True, slots=True)
class SummaryLineage:
    summary_id: str
    generation: int = 1
    source_summary_ids: tuple[str, ...] = ()
    facts: tuple[Fact, ...] = ()
    protected_texts: tuple[str, ...] = ()
```

Identity and ancestry of a summary message.

Lineage travels with the summary message, so it survives checkpoints and
needs no state in the engine.

**Attributes**

- `summary_id`: The summary message ID.
- `generation`: 1 for a first summary, 2 for a summary of a summary, and
  so on.
- `source_summary_ids`: IDs of the earlier summaries this one replaced.
- `facts`: Facts that later summarizations must keep, after the messages
  they came from are gone.
- `protected_texts`: Exact text that later summarizations must retain.

#### `SummaryLineage.to_dict` { #contextsage.SummaryLineage.to_dict }

```python
def to_dict(self) -> dict[str, object]: ...
```

Return the lineage as a JSON-compatible dictionary.

Framework adapters store this dictionary in the native message's
metadata and read it back with `from_dict`.

#### `SummaryLineage.from_dict` { #contextsage.SummaryLineage.from_dict }

```python
@classmethod
def from_dict(cls, record: object, *, summary_id: str) -> SummaryLineage: ...
```

Read and validate a lineage record written by `to_dict`.

**Arguments**

- `record`: The stored record, of any type.
- `summary_id`: The ID of the message the record belongs to, if known.

**Returns**

The lineage.

**Raises**

- `ConfigurationError`: If a lineage field is missing, malformed, or inconsistent.

### `Role` { #contextsage.Role }

```python
type Role = Literal["system", "user", "assistant", "tool"]
```

Who wrote a message: the system prompt, the user, the agent's model or a tool.

## Budgets and reduction

### `ModelBudget` { #contextsage.ModelBudget }

```python
@dataclass(frozen=True, slots=True)
class ModelBudget:
    limit: int
    kind: LimitKind = "input"
    reserved_output_tokens: int = 0
    overhead_tokens: int = 0
    safety_margin: float = 0.0
```

A model's input limit or combined input/output context window.

**Arguments**

- `limit`: Maximum input tokens, or the combined context-window size.
- `kind`: ``"input"`` for an input-only limit; ``"context"`` for a
  combined input/output window.
- `reserved_output_tokens`: Response tokens reserved from a combined
  context window. Input-only limits must not specify a reservation.
- `overhead_tokens`: Input tokens not represented by the counted messages,
  such as provider framing or tool schemas.
- `safety_margin`: Fraction of ``limit`` kept free as a buffer.

**Raises**

- `ConfigurationError`: If the budget is invalid or leaves no input room.

#### `ModelBudget.available_tokens` { #contextsage.ModelBudget.available_tokens }

```python
@property
def available_tokens(self) -> int: ...
```

Return the tokens available for counted messages.

### `SourceRange` { #contextsage.SourceRange }

```python
@dataclass(frozen=True, slots=True)
class SourceRange:
    message_index: int
    start: int
    end: int
```

A half-open range of characters in one original message.

### `GroupAssignment` { #contextsage.GroupAssignment }

```python
@dataclass(frozen=True, slots=True)
class GroupAssignment:
    message_index: int
    group_id: str
    start: int = 0
    end: int | None = None
```

Assign a message or part of its text to a caller-defined group.

``end=None`` means the end of the message. Positions refer to the
messages received by the grouping policy and are zero-based.

### `GroupingPolicy` { #contextsage.GroupingPolicy }

```python
class GroupingPolicy(ABC): ...
```

Assign source ranges to task, source, section or other groups.

#### `GroupingPolicy.assign` { #contextsage.GroupingPolicy.assign }

```python
@abstractmethod
async def assign(self, messages: Sequence[Message]) -> Sequence[GroupAssignment]: ...
```

Return non-overlapping assignments for the supplied history.

### `MessageGrouping` { #contextsage.MessageGrouping }

```python
class MessageGrouping(GroupingPolicy): ...
```

Group messages by their explicit ``Message.group_id`` values.

### `ReductionChunk` { #contextsage.ReductionChunk }

```python
@dataclass(frozen=True, slots=True)
class ReductionChunk:
    tokens: int
    sources: tuple[SourceRange, ...]
    group_id: str | None = None
    run: int = 0
    barrier: int = 0
    is_summary: bool = False
    locked: bool = False
```

Content-free description of a chunk offered to a reduction strategy.

``run`` identifies a contiguous group run in the source timeline. Source
ranges refer to the prepared history, before model summarization.

### `ReductionPlan` { #contextsage.ReductionPlan }

```python
@dataclass(frozen=True, slots=True)
class ReductionPlan:
    groups: tuple[tuple[int, ...], ...]
    concurrent: bool = False
```

Groups of zero-based chunk indexes to summarize in one planning step.

Every group is nonempty; groups must not overlap. Chunks omitted from the
plan remain untouched. The engine validates all plans and model requests.

### `ReductionStrategy` { #contextsage.ReductionStrategy }

```python
class ReductionStrategy(ABC): ...
```

Plan reduction steps; the engine owns model calls and safety checks.

#### `ReductionStrategy.name` { #contextsage.ReductionStrategy.name }

```python
@property
def name(self) -> str: ...
```

Return the content-free strategy name used in events.

#### `ReductionStrategy.plan` { #contextsage.ReductionStrategy.plan }

```python
@abstractmethod
async def plan(self, chunks: Sequence[ReductionChunk]) -> ReductionPlan: ...
```

Choose disjoint groups of chunks to reduce next.

### `SequentialReduction` { #contextsage.SequentialReduction }

```python
class SequentialReduction(ReductionStrategy): ...
```

Fold a chronological prefix into one summary and stop when it fits.

### `HierarchicalReduction` { #contextsage.HierarchicalReduction }

```python
class HierarchicalReduction(ReductionStrategy): ...
```

Summarize chunks, then recursively merge adjacent summaries.

### `GroupedReduction` { #contextsage.GroupedReduction }

```python
class GroupedReduction(ReductionStrategy):
    def __init__(self, config: GroupedReductionConfig | None = None) -> None: ...
```

Reduce explicit groups without inferring topic membership.

**Arguments**

- `config`: Grouping, inner strategy, order and dependencies. Defaults to
  `GroupedReductionConfig()`.

**Raises**

- `ConfigurationError`: If ``config`` is not a `GroupedReductionConfig`.

#### `GroupedReduction.config` { #contextsage.GroupedReduction.config }

```python
@property
def config(self) -> GroupedReductionConfig: ...
```

The immutable configuration this strategy was created with.

### `GroupedReductionConfig` { #contextsage.GroupedReductionConfig }

```python
@dataclass(frozen=True, slots=True, kw_only=True)
class GroupedReductionConfig:
    grouping: GroupingPolicy = field(default_factory=MessageGrouping)
    inner: SequentialReduction | HierarchicalReduction = field(default_factory=SequentialReduction)
    order: GroupOrder = "timeline"
    dependencies: Mapping[str, Sequence[str]] = field(default_factory=dict)
```

Configuration of a `GroupedReduction`.

**Attributes**

- `grouping`: Assigns groups. Defaults to `MessageGrouping`.
- `inner`: Sequential or hierarchical reduction within each group. The
  default is `SequentialReduction`.
- `order`: Preserve contiguous timeline runs, or explicitly opt into
  consolidating noncontiguous runs by group.
- `dependencies`: Additional prior groups to provide as reference context
  for each group. Prior context from the same group is always carried.
  Future content is never supplied to an earlier timeline run. Stored
  as a read-only mapping of de-duplicated tuples.

**Raises**

- `ConfigurationError`: If the grouping, inner strategy, order or
  dependencies are invalid.

## Extension ABCs

### `FrameworkAdapter` { #contextsage.FrameworkAdapter }

```python
class FrameworkAdapter[NativeT](ABC): ...
```

Converts an agent framework's messages to and from [`contextsage.Message`](#contextsage.Message).

Implement `to_message` and `from_message`; `to_messages` and
`from_messages` convert whole histories. Keep the framework object in
`contextsage.Message.native` so that `from_message` can return it unchanged,
or update it in place of rebuilding, when ContextSage did not rewrite it.
Preserve lineage, group IDs and protected spans across framework metadata
and checkpoints, including metadata changes on otherwise unchanged text.

[`contextsage.integrations.langchain.LangChainAdapter`](#contextsage.integrations.langchain.LangChainAdapter) is the reference
implementation.

#### `FrameworkAdapter.propagated_errors` { #contextsage.FrameworkAdapter.propagated_errors }

```python
@property
def propagated_errors(self) -> tuple[type[BaseException], ...]: ...
```

Exceptions from the summary model that must reach the framework.

Frameworks that signal control flow with exceptions, such as LangGraph
interrupts, list those exception types here. ContextSage re-raises them
unchanged instead of wrapping them. The default is none.

#### `FrameworkAdapter.to_message` { #contextsage.FrameworkAdapter.to_message }

```python
@abstractmethod
def to_message(self, native: NativeT) -> Message: ...
```

Convert one framework message.

**Arguments**

- `native`: The framework's message.

**Returns**

The neutral message, with ``native`` set to the original object.

#### `FrameworkAdapter.from_message` { #contextsage.FrameworkAdapter.from_message }

```python
@abstractmethod
def from_message(self, message: Message) -> NativeT: ...
```

Convert one neutral message back to the framework's type.

**Arguments**

- `message`: A message from the rewritten history. Summaries and
  restated facts are new messages with no ``native`` object.

**Returns**

The framework's message.

#### `FrameworkAdapter.to_messages` { #contextsage.FrameworkAdapter.to_messages }

```python
def to_messages(self, natives: Sequence[NativeT]) -> list[Message]: ...
```

Convert a framework history; see `to_message`.

#### `FrameworkAdapter.from_messages` { #contextsage.FrameworkAdapter.from_messages }

```python
def from_messages(self, messages: Sequence[Message]) -> list[NativeT]: ...
```

Convert a rewritten history back; see `from_message`.

### `TokenCounter` { #contextsage.TokenCounter }

```python
class TokenCounter(ABC): ...
```

Counts the tokens a list of messages occupies in a model's context.

Implement `count` with the model's own tokenizer when exact budgets
matter. The engine counts histories and complete summary requests, so
cache per message when counting is expensive, as
[`contextsage.TokenizerTokenCounter`](#contextsage.TokenizerTokenCounter) does.

#### `TokenCounter.count` { #contextsage.TokenCounter.count }

```python
@abstractmethod
async def count(self, messages: Sequence[Message]) -> int: ...
```

Return the number of tokens ``messages`` occupy.

**Arguments**

- `messages`: Messages in history order.

**Returns**

A non-negative token count.

### `PreservationPolicy` { #contextsage.PreservationPolicy }

```python
class PreservationPolicy(ABC): ...
```

Decides how readily content is compacted and summarized away.

Structural signals always win: user corrections, identifiers the user
stated or that appear next to failures, and both sides of a contradiction
are must-preserve under every policy, and repetitive content is always
compressible. A policy sets the importance thresholds for everything else
and how far JSON may be compacted.

Use [`contextsage.BalancedPolicy`](#contextsage.BalancedPolicy), [`contextsage.MaximumPreservationPolicy`](#contextsage.MaximumPreservationPolicy)
or [`contextsage.MaximumCompressionPolicy`](#contextsage.MaximumCompressionPolicy), or subclass this.

#### `PreservationPolicy.name` { #contextsage.PreservationPolicy.name }

```python
@property
def name(self) -> str: ...
```

Name reported in logs; the class name by default.

#### `PreservationPolicy.thresholds` { #contextsage.PreservationPolicy.thresholds }

```python
@property
@abstractmethod
def thresholds(self) -> PreservationThresholds: ...
```

The importance cut-offs of this policy.

#### `PreservationPolicy.json_compaction` { #contextsage.PreservationPolicy.json_compaction }

```python
@property
@abstractmethod
def json_compaction(self) -> JSONCompaction: ...
```

How far JSON documents may be compacted.

### `EventSink` { #contextsage.EventSink }

```python
class EventSink(ABC): ...
```

Receives one [`contextsage.SummarizationEvent`](#contextsage.SummarizationEvent) per rewritten history.

Implement `emit`; override `flush` and `close` if the destination buffers
events or holds a connection. A sink that raises is logged and skipped:
observability never fails an agent run.

#### `EventSink.emit` { #contextsage.EventSink.emit }

```python
@abstractmethod
async def emit(self, event: SummarizationEvent) -> None: ...
```

Deliver one event.

**Arguments**

- `event`: Aggregate, content-free record of one summarization.

#### `EventSink.flush` { #contextsage.EventSink.flush }

```python
async def flush(self) -> None: ...
```

Deliver buffered events. The default does nothing.

#### `EventSink.close` { #contextsage.EventSink.close }

```python
async def close(self) -> None: ...
```

Flush and release resources. The default does nothing.

### `JSONCompaction` { #contextsage.JSONCompaction }

```python
class JSONCompaction(StrEnum):
    MINIFY = "minify"
    COLLAPSE_RUNS = "collapse_runs"
    SAMPLE = "sample"
```

How far JSON documents may be compacted.

**Members**

- `MINIFY`: Remove insignificant whitespace only.
- `COLLAPSE_RUNS`: Also replace runs of identical consecutive list items with ``{"__repeated__": n, "value": item}``, which loses nothing.
- `SAMPLE`: Also keep only the first and last five entries of long lists, with ``{"__omitted__": n}`` between, after collapsing consecutive runs. Item order is always preserved. Applied only to compressible content; other content gets `COLLAPSE_RUNS`.

### `PreservationThresholds` { #contextsage.PreservationThresholds }

```python
@dataclass(frozen=True, slots=True)
class PreservationThresholds:
    must: float
    should: float
    error_must: float
```

Importance cut-offs that map a content unit to a preservation level.

**Attributes**

- `must`: Importance at or above which a unit is must-preserve.
- `should`: Importance at or above which a unit is should-preserve.
- `error_must`: Lower must-preserve cut-off for units that report errors.

**Raises**

- `ConfigurationError`: If a value is outside ``[0, 1]`` or ``should`` is
  above ``must``.

## Configuration and events

### `ContextSageConfig` { #contextsage.ContextSageConfig }

```python
@dataclass(frozen=True, slots=True, kw_only=True)
class ContextSageConfig:
    model: LanguageModel
    budget: BudgetConfig
    reduction: ReductionConfig = field(default_factory=ReductionConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    sink: EventSink | None = None
    runtime: XAIRuntime | None = None
    propagate_errors: Sequence[type[BaseException]] = ()
```

Long-lived model, budget, analysis, reduction and observability configuration.

### `BudgetConfig` { #contextsage.BudgetConfig }

```python
@dataclass(frozen=True, slots=True, kw_only=True)
class BudgetConfig:
    target: ModelBudget
    summary: ModelBudget
    target_counter: TokenCounter
    summary_counter: TokenCounter
```

The target and summary model budgets and their respective token counters.

Both counters must reflect the actual models. Account for tool definitions,
provider framing, reserved output, and any uncounted prompts in each budget.

### `ReductionConfig` { #contextsage.ReductionConfig }

```python
@dataclass(frozen=True, slots=True, kw_only=True)
class ReductionConfig:
    trigger: TriggerSpec | None = None
    keep: ContextSize | None = None
    adaptive_keep: bool | None = None
    strategy: ReductionStrategy = field(default_factory=SequentialReduction)
    max_chunk_tokens: int | None = None
    max_model_calls: int = 1024
    max_concurrency: int = 1
    protected_texts: Sequence[str] = ()
    summary_prompt: str = DEFAULT_SUMMARY_PROMPT
```

Trigger, retention, strategy, protection and work limits for reduction.

### `AnalysisConfig` { #contextsage.AnalysisConfig }

```python
@dataclass(frozen=True, slots=True, kw_only=True)
class AnalysisConfig:
    policy: PreservationPolicy = field(default_factory=BalancedPolicy)
    parsing: ParsingOptions = field(default_factory=ParsingOptions)
    identifier_patterns: Sequence[re.Pattern[str]] = DEFAULT_IDENTIFIER_PATTERNS
```

Parser, preservation policy and identifier recognition for content analysis.

### `SummarizationRequest` { #contextsage.SummarizationRequest }

```python
@dataclass(frozen=True, slots=True, kw_only=True)
class SummarizationRequest:
    messages: Sequence[Message]
    thread_id: str | None = None
    graph_id: str | None = None
    protected_texts: Sequence[str] = ()
```

One history and its per-invocation provenance scope and exact protections.

Lineage is recorded only when ``thread_id`` is set; it is scoped to
``graph_id``, or the runtime's graph when omitted, and that thread.

### `LineageQuery` { #contextsage.LineageQuery }

```python
@dataclass(frozen=True, slots=True, kw_only=True)
class LineageQuery:
    summary_id: str
    thread_id: str
    graph_id: str | None = None
```

Identify a summary and the graph and thread it was recorded under.

``graph_id`` defaults to the runtime's graph, as in `SummarizationRequest`.

### `LineageDeletion` { #contextsage.LineageDeletion }

```python
@dataclass(frozen=True, slots=True, kw_only=True)
class LineageDeletion:
    thread_id: str
    graph_id: str | None = None
```

Identify the graph and thread whose stored lineage should be removed.

``graph_id`` defaults to the runtime's graph, as in `SummarizationRequest`.

### `ParsingOptions` { #contextsage.ParsingOptions }

```python
@dataclass(frozen=True, slots=True, kw_only=True)
class ParsingOptions:
    patterns: Sequence[Pattern] | None = None
    routes: Sequence[tuple[Pattern, Parser[Aggregate] | str]] = ()
    fence_routes: Mapping[str, Parser[Aggregate] | str] = field(default_factory=dict)
    code_detector: CodeDetector | None = DEFAULT_CODE_DETECTOR
    json_codec: JSONCodec | None = None
    registry: ParserRegistry | None = None
    sink: ObservabilitySink | None = None
    backend: ExecutionBackend | None = None
    max_concurrency: int = 8
```

How ContextSage parses message text, built from parsefabric extension points.

**Attributes**

- `patterns`: Line patterns for logs, stack traces and tables. ``None``
  uses `default_patterns`; pass ``[*default_patterns(), mine]`` to
  extend them.
- `routes`: ``(selector, parser)`` pairs tried before ContextSage's JSON
  route, so a custom parser can claim lines that would otherwise be
  read as JSON. A parser may be given by name, resolved through
  ``registry``. A routed parser's name becomes the content kind of
  the lines it parses. Use parsefabric's ``CLIOutputParser`` here to
  read command output with your own ``CommandOutputBackend``.
- `fence_routes`: Parsers for fenced code blocks, by lowercase language
  tag; also by object or registry name.
- `code_detector`: Recognizes unfenced code. Defaults to parsefabric's
  shared tree-sitter detector; ``None`` disables code detection.
- `json_codec`: Decoder for JSON documents, such as a faster third-party
  JSON library. Defaults to parsefabric's strict codec.
- `registry`: Resolves parser names in ``routes`` and ``fence_routes``.
- `sink`: Receives parsefabric's parse and execution lifecycle events.
  ContextSage's own events go to [`contextsage.EventSink`](#contextsage.EventSink).
- `backend`: Where CPU-bound analysis runs. Defaults to a worker thread
  owned by the summarizer, so analysis never blocks the event loop.
  A backend you pass is yours to shut down.
- `max_concurrency`: Messages parsed concurrently. Raise it for parsers
  that wait on I/O, such as model-backed semantic parsers.

**Raises**

- `ConfigurationError`: If an option has the wrong type, or a parser is
  named without a ``registry``.

#### `ParsingOptions.prepare` { #contextsage.ParsingOptions.prepare }

```python
async def prepare(self) -> None: ...
```

Load the code detector's resources, such as tree-sitter grammars.

The summarizer calls this before its first parse. Call it at start-up
to fail fast on a host that cannot load them.

**Raises**

- `ConfigurationError`: If the detector cannot load its resources.

#### `ParsingOptions.build_parser` { #contextsage.ParsingOptions.build_parser }

```python
async def build_parser(self) -> MixedContentParser[Aggregate]: ...
```

Build the mixed-content parser, resolving named parsers.

**Returns**

The configured parser.

**Raises**

- `ConfigurationError`: If a named parser is not registered or
  parsefabric rejects the configuration.

#### `ParsingOptions.build_engine` { #contextsage.ParsingOptions.build_engine }

```python
def build_engine(self) -> ParseEngine: ...
```

Return the parsefabric engine that reports to `sink`.

### `default_patterns` { #contextsage.default_patterns }

```python
def default_patterns() -> tuple[Pattern, ...]: ...
```

Return fresh line patterns for stack traces, logs and tables.

### `SummarizationEvent` { #contextsage.SummarizationEvent }

```python
@dataclass(frozen=True, slots=True, kw_only=True)
class SummarizationEvent:
    summary_id: str | None
    generation: int
    thread_id: str | None
    trigger_reason: str
    input_messages: int
    input_tokens: int
    available_tokens: int
    overflow_tokens: int
    prepared_tokens: int
    output_messages: int
    output_tokens: int
    compression_ratio: float
    compacted_units: int
    must_preserve_units: int
    must_preserve_facts: int
    content_kinds: Mapping[str, int] = field(default_factory=FrozenDict)
    validation_status: ValidationStatus
    recovery_status: RecoveryStatus
    policy: str
    latency_ms: float
    strategy: str = "SequentialReduction"
    model_calls: int = 0
    reduction_passes: int = 0
    source_chunks: int = 0
    max_request_tokens: int = 0
    early_stopped: bool = False
```

Aggregate, content-free record of one summarization.

One event is delivered to the configured [`contextsage.EventSink`](#contextsage.EventSink) each
time the engine rewrites the message history; the default sink logs it to
the ``contextsage`` logger at ``INFO`` level. Events contain counts,
ratios and statuses only: never message content, tool output or
credentials.

**Attributes**

- `summary_id`: Message ID of the summary that now opens the history, or
  ``None`` when only deterministic compaction was applied.
- `generation`: How many summaries this one descends from: 1 for a first
  summary, 2 for a summary of a summary, and 0 when no summary was
  produced.
- `thread_id`: Conversation thread the summary belongs to, if the caller
  named one.
- `trigger_reason`: Why summarization ran.
- `input_messages`: Messages in the history before summarization.
- `input_tokens`: Tokens in the history before summarization.
- `available_tokens`: Input tokens available under the configured budget.
- `overflow_tokens`: Tokens over the trigger threshold or budget.
- `prepared_tokens`: Tokens after deterministic compaction, before the
  summary model ran.
- `output_messages`: Messages in the rewritten history.
- `output_tokens`: Tokens in the rewritten history.
- `compression_ratio`: ``output_tokens / input_tokens``.
- `compacted_units`: Content units that were compacted deterministically.
- `must_preserve_units`: Content units classified as must-preserve.
- `must_preserve_facts`: Literal facts that validation required.
- `content_kinds`: Number of content units per kind, such as ``json`` or
  ``log``.
- `validation_status`: See `ValidationStatus`.
- `recovery_status`: See `RecoveryStatus`.
- `policy`: Name of the preservation policy in effect.
- `latency_ms`: Wall-clock time spent summarizing, in milliseconds.
- `strategy`: Reduction strategy name.
- `model_calls`: Summary-model calls made during this reduction.
- `reduction_passes`: Strategy planning passes.
- `source_chunks`: Initial source chunks considered by the strategy.
- `max_request_tokens`: Largest complete summary request, as counted by
  the configured summary counter.
- `early_stopped`: Whether original rewritable messages remain untouched.

**Raises**

- `ConfigurationError`: If ``content_kinds`` is not a mapping of
  non-empty kind names to non-negative integer counts. The mapping
  is copied and stored read-only.

#### `SummarizationEvent.as_dict` { #contextsage.SummarizationEvent.as_dict }

```python
def as_dict(self) -> dict[str, object]: ...
```

Return the event as a JSON-compatible dictionary.

**Returns**

Every field, with ``content_kinds`` as a new plain dictionary.

### `ValidationStatus` { #contextsage.ValidationStatus }

```python
type ValidationStatus = Literal["passed", "failed_recovered"]
```

Outcome of checking the rewritten history.

- ``passed``: every must-preserve fact survived and every tool result still
  follows its tool call. Compaction alone always passes, because it never
  removes must-preserve content.
- ``failed_recovered``: facts were missing and ContextSage restated them.

### `RecoveryStatus` { #contextsage.RecoveryStatus }

```python
type RecoveryStatus = Literal["none_needed", "restated_facts"]
```

What ContextSage did after successful validation.

- ``none_needed``: nothing was missing.
- ``restated_facts``: missing facts were added verbatim to the summary message.

### `DEFAULT_IDENTIFIER_PATTERNS` { #contextsage.DEFAULT_IDENTIFIER_PATTERNS }

```python
DEFAULT_IDENTIFIER_PATTERNS: tuple[re.Pattern[str], ...]
```

Built-in identifiers, key-value ID assignments, source URLs and numbered entities.

### `DEFAULT_SUMMARY_PROMPT` { #contextsage.DEFAULT_SUMMARY_PROMPT }

```python
DEFAULT_SUMMARY_PROMPT: str
```

The default prompt; it must contain a ``{messages}`` placeholder.

## Built-in implementations

### `BalancedPolicy` { #contextsage.BalancedPolicy }

```python
class BalancedPolicy(PreservationPolicy): ...
```

The default: lossless JSON compaction and moderate thresholds.

### `MaximumPreservationPolicy` { #contextsage.MaximumPreservationPolicy }

```python
class MaximumPreservationPolicy(PreservationPolicy): ...
```

Keep as much as possible; JSON is only minified.

### `MaximumCompressionPolicy` { #contextsage.MaximumCompressionPolicy }

```python
class MaximumCompressionPolicy(PreservationPolicy): ...
```

Compact aggressively; long JSON lists of compressible content are sampled.

### `TokenizerTokenCounter` { #contextsage.TokenizerTokenCounter }

```python
class TokenizerTokenCounter(TokenCounter):
    def __init__(self, config: TokenizerTokenCounterConfig | None = None) -> None: ...
```

Counts messages with a parsefabric `parsefabric.compression.Tokenizer`.

Each message costs the tokens of its content, author name and tool calls,
plus a fixed per-message overhead for the chat format. Counts are cached
per message, so re-counting a growing history only tokenizes new
messages.

**Arguments**

- `config`: Tokenizer, per-message overhead and cache size. Defaults to
  `TokenizerTokenCounterConfig()`.

**Raises**

- `ConfigurationError`: If ``config`` is not a `TokenizerTokenCounterConfig`.

#### `TokenizerTokenCounter.config` { #contextsage.TokenizerTokenCounter.config }

```python
@property
def config(self) -> TokenizerTokenCounterConfig: ...
```

The immutable configuration this counter was created with.

### `TokenizerTokenCounterConfig` { #contextsage.TokenizerTokenCounterConfig }

```python
@dataclass(frozen=True, slots=True, kw_only=True)
class TokenizerTokenCounterConfig:
    tokenizer: Tokenizer = DEFAULT_TOKENIZER
    tokens_per_message: int = 3
    cache_size: int = 4096
```

Configuration of a `TokenizerTokenCounter`.

**Attributes**

- `tokenizer`: Counts the tokens of a text. Defaults to parsefabric's
  approximate tokenizer (one token per four UTF-8 bytes); pass the
  model's own tokenizer for exact budgets.
- `tokens_per_message`: Overhead added for every message.
- `cache_size`: Most messages whose counts are cached; 0 disables the
  cache.

**Raises**

- `ConfigurationError`: If a field is invalid.

### `LoggingEventSink` { #contextsage.LoggingEventSink }

```python
class LoggingEventSink(EventSink):
    def __init__(self, logger: logging.Logger | None = None) -> None: ...
```

Log every event as one structured ``INFO`` record.

The record's message is ``"contextsage summarization"`` and the event is
attached as the ``contextsage`` attribute (``extra={"contextsage": ...}``),
ready for a JSON log formatter. This is the default sink.

**Arguments**

- `logger`: Logger to write to. Defaults to the ``contextsage`` logger.

### `CompositeEventSink` { #contextsage.CompositeEventSink }

```python
class CompositeEventSink(EventSink):
    def __init__(self, sinks: Iterable[EventSink]) -> None: ...
```

Deliver every event to several sinks, in order.

A failing child sink is logged and skipped; the others still receive the
event.

**Arguments**

- `sinks`: Sinks that receive every event.

**Raises**

- `ConfigurationError`: If an item is not an `EventSink`.

#### `CompositeEventSink.sinks` { #contextsage.CompositeEventSink.sinks }

```python
@property
def sinks(self) -> tuple[EventSink, ...]: ...
```

The child sinks, in delivery order.

#### `CompositeEventSink.flush` { #contextsage.CompositeEventSink.flush }

```python
async def flush(self) -> None: ...
```

Flush every child sink, then raise any failures together.

**Raises**

- `ExceptionGroup`: If one or more child sinks failed to flush.

#### `CompositeEventSink.close` { #contextsage.CompositeEventSink.close }

```python
async def close(self) -> None: ...
```

Close every child sink, then raise any failures together.

**Raises**

- `ExceptionGroup`: If one or more child sinks failed to close.

### `OpenTelemetryEventSink` { #contextsage.OpenTelemetryEventSink }

```python
class OpenTelemetryEventSink(EventSink):
    def __init__(self, meter: Meter | None = None) -> None: ...
```

Record every event as OpenTelemetry metrics.

Instruments, all tagged with ``validation_status``, ``recovery_status``,
``policy`` and ``strategy``:

- ``contextsage.summarizations`` (counter): rewritten histories.
- ``contextsage.input_tokens`` and ``contextsage.output_tokens``
  (histograms, ``{token}``): history size before and after.
- ``contextsage.compression_ratio`` (histogram): output over input tokens.
- ``contextsage.compacted_units`` (counter): units compacted
  deterministically.
- ``contextsage.duration`` (histogram, ``ms``): time spent summarizing.
- ``contextsage.model_calls`` and ``contextsage.reduction_passes``
  (histograms): work performed per reduction.
- ``contextsage.source_chunks`` (histogram): initial source chunks.
- ``contextsage.max_request_tokens`` (histogram): largest summary request.

ContextSage does not configure an OpenTelemetry SDK; without one, the
API's no-op meter records nothing. Install ``contextsage[otel]`` for the
SDK and the OTLP exporter. Spans are recorded by the engine itself.

**Arguments**

- `meter`: Meter to create the instruments on. Defaults to
  ``metrics.get_meter("contextsage")``.

## Errors

### `ContextSageError` { #contextsage.ContextSageError }

```python
class ContextSageError(Exception): ...
```

Base class for every error raised by ContextSage.

### `ConfigurationError` { #contextsage.ConfigurationError }

```python
class ConfigurationError(ContextSageError, ValueError): ...
```

Configuration, input or a required resource is invalid or unavailable.

Raised for invalid configuration, requests and message models, and when
parsing resources cannot be loaded during preparation.

### `ReductionError` { #contextsage.ReductionError }

```python
class ReductionError(ContextSageError): ...
```

Context reduction could not safely satisfy its configured constraints.

## Optional LangChain integration

Install `contextsage[langchain]` to import
`contextsage.integrations.langchain`.

### `IntelligentSummarizationMiddleware` { #contextsage.integrations.langchain.IntelligentSummarizationMiddleware }

```python
class IntelligentSummarizationMiddleware(AgentMiddleware[AgentState[Any], Any, Any]):
    def __init__(self, config: LangChainMiddlewareConfig) -> None: ...
```

Information-aware replacement for LangChain's ``SummarizationMiddleware``.

Before each model call, the middleware runs a [`contextsage.ContextSummarizer`](#contextsage.ContextSummarizer)
on the agent's messages and, when it rewrites them, replaces the history
in the agent state. Provenance is scoped by the LangGraph thread ID.

**Arguments**

- `config`: Engine configuration and optional LangChain message adapter.

**Raises**

- `ConfigurationError`: If an argument is invalid or the model cannot be
  initialized.

#### `IntelligentSummarizationMiddleware.summarizer` { #contextsage.integrations.langchain.IntelligentSummarizationMiddleware.summarizer }

```python
@property
def summarizer(self) -> ContextSummarizer: ...
```

The engine that rewrites the history.

#### `IntelligentSummarizationMiddleware.alineage` { #contextsage.integrations.langchain.IntelligentSummarizationMiddleware.alineage }

```python
async def alineage(self, request: LineageQuery) -> tuple[ProvenanceLink, ...]: ...
```

Return the provenance of a summary; see [`contextsage.ContextSummarizer.lineage`](#contextsage.ContextSummarizer.lineage).

#### `IntelligentSummarizationMiddleware.adelete_lineage` { #contextsage.integrations.langchain.IntelligentSummarizationMiddleware.adelete_lineage }

```python
async def adelete_lineage(self, request: LineageDeletion) -> int: ...
```

Delete a thread's provenance; see [`contextsage.ContextSummarizer.delete_lineage`](#contextsage.ContextSummarizer.delete_lineage).

#### `IntelligentSummarizationMiddleware.aclose` { #contextsage.integrations.langchain.IntelligentSummarizationMiddleware.aclose }

```python
async def aclose(self) -> None: ...
```

Release the summarizer's resources; see [`contextsage.ContextSummarizer.aclose`](#contextsage.ContextSummarizer.aclose).

Also stops the event loop thread used by the synchronous hook.
Cancellation is propagated after cleanup has finished.

#### `IntelligentSummarizationMiddleware.abefore_model` { #contextsage.integrations.langchain.IntelligentSummarizationMiddleware.abefore_model }

```python
async def abefore_model(
    self,
    state: AgentState[Any],
    runtime: Runtime[Any],
) -> dict[str, Any] | None: ...
```

Summarize the history before a model call when the trigger fires.

**Returns**

A state update replacing the history, or ``None`` to leave it.

#### `IntelligentSummarizationMiddleware.before_model` { #contextsage.integrations.langchain.IntelligentSummarizationMiddleware.before_model }

```python
def before_model(
    self,
    state: AgentState[Any],
    runtime: Runtime[Any],
) -> dict[str, Any] | None: ...
```

Synchronous counterpart of `abefore_model`, for ``agent.invoke``.

The work runs on a private event loop thread; prefer ``agent.ainvoke``.

### `LangChainMiddlewareConfig` { #contextsage.integrations.langchain.LangChainMiddlewareConfig }

```python
@dataclass(frozen=True, slots=True, kw_only=True)
class LangChainMiddlewareConfig:
    context: ContextSageConfig
    adapter: LangChainAdapter | None = None
```

ContextSage configuration and the LangChain message adapter.

### `LangChainAdapter` { #contextsage.integrations.langchain.LangChainAdapter }

```python
class LangChainAdapter(FrameworkAdapter[BaseMessage]): ...
```

Converts LangChain messages to and from [`contextsage.Message`](#contextsage.Message).

Summaries are ``HumanMessage`` objects marked with
``additional_kwargs={"lc_source": "summarization"}``, with the lineage
record under ``additional_kwargs["contextsage"]``. Messages whose content
is not plain text, such as image blocks, are never rewritten. Group labels
and protected spans use `GROUP_KEY` and `PROTECTED_SPANS_KEY`.

### `LangChainSummaryModel` { #contextsage.integrations.langchain.LangChainSummaryModel }

```python
class LangChainSummaryModel(LanguageModel):
    def __init__(self, model: str | BaseChatModel) -> None: ...
```

A `parsefabric.LanguageModel` backed by a LangChain chat model.

Summary calls carry ``lc_source="summarization"`` metadata and
LangGraph's ``nostream`` tag, so their tokens never appear in the agent's
streamed messages.

**Arguments**

- `model`: A LangChain chat model, or an ``init_chat_model`` identifier
  such as ``"openai:gpt-5-mini"``.

**Raises**

- `ConfigurationError`: If the model cannot be initialized.

#### `LangChainSummaryModel.model` { #contextsage.integrations.langchain.LangChainSummaryModel.model }

```python
@property
def model(self) -> BaseChatModel: ...
```

The wrapped chat model.

#### `LangChainSummaryModel.max_input_tokens` { #contextsage.integrations.langchain.LangChainSummaryModel.max_input_tokens }

```python
@property
def max_input_tokens(self) -> int | None: ...
```

The input token limit from the model's profile, if it declares one.

### `LangChainTokenCounter` { #contextsage.integrations.langchain.LangChainTokenCounter }

```python
class LangChainTokenCounter(TokenCounter):
    def __init__(
        self,
        counter: Callable[[Sequence[BaseMessage]], int] = count_tokens_approximately,
        *,
        adapter: LangChainAdapter | None = None,
    ) -> None: ...
```

Counts tokens with a LangChain message-counting function.

**Arguments**

- `counter`: Counts a list of LangChain messages. Defaults to
  ``count_tokens_approximately``.
- `adapter`: Converts messages to LangChain messages.

### `GROUP_KEY` { #contextsage.integrations.langchain.GROUP_KEY }

```python
GROUP_KEY = "contextsage_group"
```

Key of an explicit group label in a message's ``additional_kwargs``.

### `LINEAGE_KEY` { #contextsage.integrations.langchain.LINEAGE_KEY }

```python
LINEAGE_KEY = "contextsage"
```

Key of the lineage record in a summary message's ``additional_kwargs``.

### `PROTECTED_SPANS_KEY` { #contextsage.integrations.langchain.PROTECTED_SPANS_KEY }

```python
PROTECTED_SPANS_KEY = "contextsage_protected_spans"
```

Key of exact protected character ranges in ``additional_kwargs``.
