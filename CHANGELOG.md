# Changelog

Notable changes to ContextSage are recorded here. Entries focus on released
features and improvements.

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
- Upgraded to parsefabric 2 and agxai 2 and to the latest stable releases of
  every dependency.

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

[2.0.0]: https://github.com/smuniharish/contextsage/releases/tag/v2.0.0
[1.0.1]: https://github.com/smuniharish/contextsage/releases/tag/v1.0.1
