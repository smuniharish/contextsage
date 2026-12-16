---
name: contextsage-extend
description: >-
  Use this skill when extending ContextSage with a custom agent
  FrameworkAdapter, parsefabric LanguageModel, Tokenizer, parser, JSON codec,
  execution backend, or lifecycle sink; a ContextSage TokenCounter,
  PreservationPolicy, GroupingPolicy, ReductionStrategy, or EventSink; or an agxai ProvenanceStore, provider,
  plugin, or capture policy. Also use it to test or debug one of those
  components. Use contextsage for normal integration and configuration. Do
  not use it to build an agent framework, retrieval system, or memory API.
license: Apache-2.0
compatibility: >-
  Python 3.12 or newer with contextsage 2.x installed. Install
  contextsage[langchain] only when the adapter integrates LangChain.
metadata:
  version: "2.0.1"
  documentation: "https://contextsage.readthedocs.io/en/latest/guide/integrations/"
---

# Extending ContextSage

ContextSage keeps framework and provider choices at explicit extension
boundaries. Implement the existing abstract base class for the component you
need; do not add a parallel extension interface.

## Choose the boundary

| Requirement | Component |
| --- | --- |
| Adapt messages from Agno, CrewAI or an in-house loop | `FrameworkAdapter[NativeT]` |
| Generate summaries | parsefabric `LanguageModel` passed as `ContextSageConfig(model=...)` |
| Count tokens | ContextSage `TokenCounter`, or parsefabric `Tokenizer` in `TokenizerTokenCounterConfig` for `TokenizerTokenCounter`, in `BudgetConfig` |
| Change content recognition | parsefabric `Pattern`, `Parser`, `JSONCodec`, `CodeDetector` and `ParsingOptions` in `AnalysisConfig` |
| Change parsing execution or lifecycle telemetry | parsefabric `ExecutionBackend` or `ObservabilitySink` in `ParsingOptions` |
| Change importance and JSON compaction | ContextSage `PreservationPolicy` in `AnalysisConfig` |
| Assign task or source groups | ContextSage `GroupingPolicy` in `GroupedReductionConfig(grouping=...)` for `GroupedReduction`; dependency groups are model context only and never enter lineage |
| Plan custom bounded reduction | ContextSage `ReductionStrategy` and `ReductionPlan` in `ReductionConfig` |
| Export summary events | ContextSage `EventSink` in `ContextSageConfig` |
| Persist summary lineage | agxai `ProvenanceStore`, registered on the `XAIRuntime` passed as `ContextSageConfig(runtime=...)` |
| Change other agxai capabilities | `ObservabilityProvider`, `AttributionEngine`, `ExplanationEngine`, `PolicyProvider`, `CapturePolicy`, `XAIPlugin`, or custom state capture |

The [integration guide](https://contextsage.readthedocs.io/en/latest/guide/integrations/)
documents the available customizations and the
[downstream example](https://github.com/smuniharish/contextsage/blob/master/examples/downstream_customization.py)
demonstrates implementations.

## Workflow

1. Confirm the installed ContextSage, parsefabric and agxai versions. Read the
   public ABC and constructor signature from those versions before writing
   methods.
2. Implement only the selected boundary. Keep async methods async, propagate
   cancellation, and let validation failures surface at configuration time.
3. For a `FrameworkAdapter`, preserve native messages when unchanged and
   round-trip summary `lineage`, group IDs and protected spans through
   framework metadata or checkpoint state. Metadata changes require an update
   even when content is unchanged. `ToolCall.arguments` accepts JSON-compatible
   values only and is a deep read-only copy (non-JSON values raise
   `ConfigurationError`); use `ToolCall.copy_arguments()` when the framework
   needs an independent mutable dict.
4. For a custom store, implement agxai's `ProvenanceStore` ABC and follow its
   store contract; its `get`, `parents` and `children` take a `RecordLookup`.
   Register it with `runtime.register(store)`
   on an `agxai.XAIRuntime` and pass that runtime as
   `ContextSageConfig(runtime=...)`; ContextSage does not define a separate
   database-store API, and it never closes a runtime you supply.
5. Add contract-focused tests using a disposable store or scripted component.
   Test close/flush ownership, ordering, retries and failure behavior where
   they apply.
6. Run targeted tests, Ruff, Pyrefly and the relevant example. Update docs
   and this package's skill only for verified behavior.

## Adapter invariants

- Convert only the fields needed by `contextsage.Message`; preserve tool-call
  IDs, roles, message IDs and stable framework metadata.
- Set `Message.native` to the source object so unchanged messages can be
  reused.
- Convert new summary and recovery messages back to native messages.
- Propagate framework control-flow exceptions through
  `FrameworkAdapter.propagated_errors`.
- Preserve `SummaryLineage` across checkpoints to keep later generations
  connected.
- Preserve `group_id` and `protected_spans` across conversions and checkpoints.

## Reduction invariants

- Supply explicit target and summary budgets with model-specific counters;
  count complete requests and account for provider framing.
- A custom `GroupingPolicy` assigns non-overlapping source ranges. A custom
  `ReductionStrategy` returns disjoint chunk groups; the engine retains
  omitted chunks and enforces model-call, budget and protection checks.
- Preserve timeline order by default; opt into grouped reordering only when
  the application accepts it. Never infer task membership.
- Exercise exact-text requirements and unsatisfiable budgets. Propagate
  `ReductionError`; do not turn unsafe results into success-shaped fallbacks.

## Dependency-component invariants

- Follow the exact dependency ABC. Do not use structural typing in place of
  the documented subclass.
- Keep ContextSage event sinks and parsefabric lifecycle sinks distinct; they
  receive different event models.
- Configure agxai with agxai's own `XAIRuntime` and `register` API; agxai
  validates component types when they are registered.
- Keep data-minimization and error behavior explicit. Events must not contain
  conversation content or credentials.

## Verification

The repository's [downstream customization example](https://github.com/smuniharish/contextsage/blob/master/examples/downstream_customization.py)
exercises a custom tokenizer, parser lifecycle sink, execution backend,
agxai store, capture policy and observability provider. Use the
[testing guide](https://contextsage.readthedocs.io/en/latest/development/testing/)
for test commands and the
[API reference](https://contextsage.readthedocs.io/en/latest/reference/)
for public signatures.
