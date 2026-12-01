# Architecture

ContextSage is an asynchronous, framework-neutral summarization engine. It
coordinates parsefabric for content analysis and agxai for summary lineage,
while applications provide a summary model and translate their own messages
through a `FrameworkAdapter`.

<figure class="diagram" markdown="span">
  ![An agent framework converts messages with FrameworkAdapter, passes a neutral history through the async ContextSummarizer, and receives rewritten messages with provenance and events.](assets/diagrams/architecture.png){ width="720" }
  <figcaption>The framework-neutral engine and its integration boundaries.</figcaption>
</figure>

## Data flow

Applications convert framework messages into a neutral history, call the
summarizer, and convert any replacement history back. The configured model,
provenance store and event sink provide the external integration boundaries.
When no rewrite is needed, `SummarizationResult.changed` is false.

## Components

| Component | Responsibility |
| --- | --- |
| `ContextSummarizer` | Coordinates asynchronous budget checks, analysis, model calls, validation, recovery, provenance and events |
| `Message` | Neutral message with text, tool relationships, grouping, exact spans, native message and lineage |
| `FrameworkAdapter` | Converts native messages to and from the neutral model |
| parsefabric | Parses mixed content, routes custom parsers, runs analysis away from the event loop, and supplies model/tokenizer ABCs |
| `PreservationPolicy` | Sets importance thresholds and JSON compaction level |
| `TokenCounter` | Counts the full history for the selected model |
| `ReductionStrategy` | Plans sequential, hierarchical or explicitly grouped chunk reduction |
| `GroupingPolicy` | Assigns source ranges to caller-defined groups |
| agxai runtime | Stores provenance and routes registered capabilities |
| `EventSink` | Receives content-free `SummarizationEvent` records |

## Design properties

- **Async-first:** engine, model, persistence and event-delivery operations are
  awaited. CPU-bound parsing uses an execution backend.
- **Framework-neutral:** the core wheel has no LangChain or LangGraph
  dependency. Optional integrations adapt native types at the boundary.
- **Deterministic analysis:** parsing, scoring, compaction and validation are
  deterministic for the same history and configuration; only summary text is
  generated.
- **Bounded reduction:** rendered summary requests and the rewritten history
  are checked against separate model budgets. Selected facts, explicit exact
  text and tool relationships are checked; semantics are not guaranteed.
- **Content-free events:** summary telemetry reports counts and statuses,
  not message content or credentials.
- **Explicit extension points:** project and dependency customization uses
  abstract base classes and validated configuration objects.

See [how it works](guide/how-it-works.md) and
[downstream integrations](guide/integrations.md).
