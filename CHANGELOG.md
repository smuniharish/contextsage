# Changelog

Notable changes to ContextSage are recorded here. Entries focus on released
features and improvements.

## [2.0.2]

- Reject tool arguments nested deeper than 256 containers with
  `ConfigurationError`, rather than allowing excessive nesting to exhaust
  Python's recursion limit.

## [2.0.1]

- `GroupedReduction` and `TokenizerTokenCounter` are configured from the
  immutable, validated `GroupedReductionConfig` and
  `TokenizerTokenCounterConfig`, matching the single-object configuration of
  every other public component.
- `ToolCall.arguments` accepts JSON-compatible values only (`None`, strings,
  booleans, integers, finite floats, string-keyed mappings, lists and tuples)
  and stores a deep, immutable copy; anything else raises
  `ConfigurationError` naming the offending path. `ToolCall.copy_arguments()`
  returns an independent, mutable deep copy for framework adapters.
- `SummarizationEvent.content_kinds` is validated (non-empty string keys,
  non-negative integer counts) and stored as an immutable copy.
- Summary provenance covers only the content a summary replaces: dependency
  and other reference context reaches the model but never enters source IDs,
  source-summary IDs, generation, facts, protected text or lineage.
- The default and supplied agxai runtimes are configured with `XAIConfig`,
  and components are registered with `runtime.register(component)`.
- The LangChain summary model's calls carry LangGraph's `TAG_NOSTREAM` tag,
  keeping summary tokens out of every agent stream.
- Upgraded to agxai 2.0.2 and the latest stable releases of every dependency.

## [2.0.0]

- Configured `ContextSummarizer` from one immutable, validated
  `ContextSageConfig`, composed of `BudgetConfig`, `ReductionConfig` and
  `AnalysisConfig`.
- Every public operation takes one request object and returns one result:
  `summarize(SummarizationRequest) -> SummarizationResult`,
  `lineage(LineageQuery)` and `delete_lineage(LineageDeletion)`.
  `SummarizationResult.changed` reports whether the history was rewritten.
- Configured the LangChain middleware from `LangChainMiddlewareConfig`.
- Accepted any agxai `XAIRuntime` directly, so every agxai component
  (provenance stores, providers, capture policies, plugins) is registered
  with agxai's own API.
- Required explicit target and summary budgets and token counters, and
  always validate facts, tool relationships and exact text.
- Reported invalid public input as `ConfigurationError` throughout.
- Native multi-pass reduction with sequential, hierarchical and grouped
  strategies; safe close, cancellation and cross-loop lifecycle handling.
- Reduction asks each summary for its share of the remaining deficit, and
  rewrites a lone summary only when no new content or merge is left, keeping
  model calls bounded on interleaved grouped timelines.
- Scoped provenance to the graph and thread: `LineageQuery` and
  `LineageDeletion` take a required `thread_id` and an optional `graph_id`,
  graphs that reuse a thread ID stay isolated, and requests without a thread
  record no provenance links.
- JSON compaction keeps number literals, key order and duplicate keys exactly
  as written, and never reorders list items; non-standard JSON is left as is.
- Upgraded to parsefabric 2 and agxai 2 and to the latest stable releases of
  every dependency.

## [1.0.2]

- Added live PyPI download badges to the README and documentation home page.
- Fixed the installation check example and improved preservation diagram
  readability.
- Simplified public architecture diagrams while retaining integration,
  configuration, validation and recovery guidance.
- Corrected documentation links to repository examples and contributor guides.
- Documented independently maintained dependency and integration Agent Skills.
- Refreshed the dependency lockfile and development tooling, and documented
  maintainer-controlled manual release steps.
- Raised the minimum supported versions of agxai, parsefabric, the optional
  LangChain integration and several example dependencies to current stable
  releases.
- Made the generated API overview more conceptual and clarified upstream
  skill availability and installation options.

## [1.0.1]

- Added the asynchronous, framework-neutral `ContextSummarizer` engine and
  message adapter ABC.
- Added optional LangChain integration and kept its dependencies out of the
  core installation.
- Exposed parsefabric and agxai customization, including durable provenance
  stores and custom parsing, execution, telemetry and policy components.
- Added async lineage lookup and deletion, event sinks, OpenTelemetry
  instrumentation, examples and production documentation.
- Updated package metadata, dependency groups, examples, CI and Zensical
  documentation, with an API reference generated from the source.

[2.0.2]: https://pypi.org/project/contextsage/2.0.2/
[2.0.1]: https://pypi.org/project/contextsage/2.0.1/
[2.0.0]: https://pypi.org/project/contextsage/2.0.0/
[1.0.2]: https://pypi.org/project/contextsage/1.0.2/
[1.0.1]: https://github.com/smuniharish/contextsage/releases/tag/v1.0.1
