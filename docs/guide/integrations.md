# Framework and package integrations

The ContextSage core accepts `Message` objects and a parsefabric
`LanguageModel`. It has no framework dependency. An adapter translates a
framework's message types at the boundary, leaving summarization behavior
identical across integrations.

## Custom frameworks

Implement `FrameworkAdapter[NativeT]` as an ABC. `to_message` preserves the
framework object in `Message.native`; `from_message` returns or updates native
messages where possible and creates framework messages for summaries. Override
`propagated_errors` for framework control-flow exceptions.

<!-- docs-test: skip -->
```python
class MyAdapter(FrameworkAdapter[NativeMessage]):
    def to_message(self, native: NativeMessage) -> Message: ...

    def from_message(self, message: Message) -> NativeMessage: ...
```

Convert a full history with `adapter.to_messages`, pass it to
`ContextSummarizer.summarize`, and convert `result.messages` back with
`adapter.from_messages`. Store `Message.lineage`, `group_id` and
`protected_spans` in framework metadata or checkpoint state so ancestry and
exact-text requirements survive later turns. Do not reuse a native message
based on content equality alone when its metadata has changed. Tool-call
arguments must be JSON-compatible: `ToolCall` stores a deep, read-only copy
and raises `ConfigurationError` for anything else, and
`ToolCall.copy_arguments()` returns an independent mutable copy for the
native message. See the
[custom framework example](https://github.com/smuniharish/contextsage/blob/master/examples/custom_framework.py).

## LangChain

Install `contextsage[langchain]` to use the optional integration:

<!-- docs-test: skip -->
```python
from contextsage import BudgetConfig, ContextSageConfig, ModelBudget, ReductionConfig
from contextsage.integrations.langchain import (
    IntelligentSummarizationMiddleware,
    LangChainMiddlewareConfig,
    LangChainSummaryModel,
    LangChainTokenCounter,
)

summarizer_model = LangChainSummaryModel(summary_model)
counter = LangChainTokenCounter()
middleware = IntelligentSummarizationMiddleware(
    LangChainMiddlewareConfig(
        context=ContextSageConfig(
            model=summarizer_model,
            budget=BudgetConfig(
                target=ModelBudget(128_000),
                summary=ModelBudget(summarizer_model.max_input_tokens or 64_000),
                target_counter=counter,
                summary_counter=counter,
            ),
            reduction=ReductionConfig(
                trigger=("tokens", 100_000),
                keep=("messages", 20),
            ),
        )
    )
)
agent = create_agent(model=agent_model, tools=tools, middleware=[middleware])
```

The integration provides:

- `LangChainAdapter` for native messages and lineage, grouping and exact-span metadata.
- `LangChainSummaryModel` for asynchronous chat-model calls. Its
  `max_input_tokens` property reads the chat model's profile, if it declares
  one, so you can build the summary `ModelBudget` from it.
- `LangChainTokenCounter` using LangChain's token-counting function.
- `LangChainMiddlewareConfig` combining a `ContextSageConfig` with an
  optional custom `LangChainAdapter`.
- `IntelligentSummarizationMiddleware` for LangChain agents and Deep Agents.

`LINEAGE_KEY`, `GROUP_KEY` and `PROTECTED_SPANS_KEY` identify the supported
`additional_kwargs` metadata. Budgets are always explicit; the middleware
never infers the target model's limit. Access the engine through
`middleware.summarizer`; use `alineage(LineageQuery(...))` and
`adelete_lineage(LineageDeletion(...))` for asynchronous provenance
operations, and `await middleware.aclose()` when the agent shuts down. The
middleware records provenance under the LangGraph thread ID, and under the
LangGraph Platform graph ID when one is present, otherwise the runtime's
graph; pass the same IDs in those requests.

### What ContextSage reuses from LangChain

The middleware reuses LangChain's chat-model `ainvoke`, LangGraph's
`TAG_NOSTREAM` tag (so summary tokens never appear in the agent's stream),
`count_tokens_approximately` as the default counter, the `lc_source`
summary marker, and LangGraph's `REMOVE_ALL_MESSAGES` state update.
LangChain's `DEFAULT_SUMMARY_PROMPT` contains `{messages}` and can be passed
as `ReductionConfig(summary_prompt=...)`.

It does not delegate to LangChain's `SummarizationMiddleware`. That
middleware replaces everything before its cutoff (including protected
content) with one summary, trims the summarized input to its newest tokens,
and can only reject a summary by aborting the agent step. ContextSage's
decisions about what to keep verbatim, how to split oversized input across
bounded calls, and how to validate and recover a summary cannot be expressed
through its summarizer hook, so ContextSage orchestrates the summary calls
itself.

## Downstream customization

ContextSage intentionally forwards its dependency extension points.

### parsefabric

Use `AnalysisConfig(parsing=ParsingOptions(...))` to supply all
parser-related customization:

- `LanguageModel` for summary generation.
- `Tokenizer` through `TokenizerTokenCounter`.
- `Pattern` objects and parser routes, either direct or registry-resolved.
- Fenced-code parsers and code detector.
- JSON codec.
- Parse/execution lifecycle `ObservabilitySink`.
- CPU/I/O `ExecutionBackend` and message-level concurrency.

Each parsefabric component follows the dependency's ABC. See
[content parsing](content-parsing.md) and
[downstream customization](https://github.com/smuniharish/contextsage/blob/master/examples/downstream_customization.py).

### agxai

Create an `agxai.XAIRuntime` and pass it as `ContextSageConfig.runtime`. The
runtime takes one `XAIConfig` carrying the application, tenant and graph
IDs, state capture, redaction, failure mode and concurrency settings. Add
`XAIPlugin` instances through `runtime.plugins`.

Register components with `runtime.register(component)`; the runtime binds
each one to every capability its class implements:

- `ProvenanceStore`.
- `ObservabilityProvider`, `AttributionEngine`, `ExplanationEngine`, and
  `PolicyProvider`.
- `CapturePolicy`.

Use the same runtime with agent instrumentation when summaries should appear
in the same graph. ContextSage flushes a supplied runtime but never closes
it; close it when your application shuts down.

### ContextSage and telemetry

ContextSage defines ABCs for `FrameworkAdapter`, `TokenCounter`,
`PreservationPolicy`, `GroupingPolicy`, `ReductionStrategy` and `EventSink`.
Its event sinks include structured
logging, composite delivery and OpenTelemetry. Implement an `EventSink` for
another telemetry backend.

## Package and extra inventory

| Package | Install scope | Role |
| --- | --- | --- |
| `parsefabric` | Core dependency | Message parsing, language-model and tokenizer ABCs, parser and execution extension points |
| `agxai` | Core dependency | Runtime, provenance storage and registered capabilities |
| `opentelemetry-api` | Core dependency | Tracing API used by ContextSage |
| `langchain`, `langchain-core`, `langgraph` | `contextsage[langchain]` | Optional framework integration |
| `opentelemetry-sdk`, `opentelemetry-exporter-otlp-proto-http` | `contextsage[otel]` | Optional OpenTelemetry export |
| `deepagents`, `langchain-openai`, `langgraph-swarm`, `openai`, `prometheus-client`, `psycopg`, `python-dotenv`, `sqlglot` | Development `examples` group | Runnable demos and service-backed verification; not runtime requirements |

Install `contextsage[all]` to combine both optional extras. The package does
not require unrelated logging or storage frameworks; choose the providers
that fit your application.
