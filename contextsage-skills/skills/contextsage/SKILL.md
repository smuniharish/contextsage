---
name: contextsage
description: >-
  Use this skill when integrating, configuring, testing, or debugging the
  ContextSage Python package in an AI agent: long histories, large tool
  results, oversized context, model budgets, sequential or hierarchical
  reduction, grouped tasks, exact protected text, lost facts, summary-model
  failures, async framework adapters, LangChain integration, events, or
  provenance. Use contextsage-extend
  when implementing a custom framework adapter, parser, event sink, token
  counter, preservation policy, or downstream agxai/parsefabric component.
  Do not use it to build retrieval or long-term memory, or to summarize
  documents outside an agent conversation.
license: Apache-2.0
compatibility: >-
  Python 3.12 or newer. Install contextsage from PyPI; install
  contextsage[langchain] for the optional LangChain and LangGraph integration.
metadata:
  version: "2.0.2"
  documentation: "https://contextsage.readthedocs.io/"
---

# ContextSage

ContextSage is an asynchronous, framework-neutral engine for summarizing
agent message histories while preserving facts, tool relationships and
lineage. The core uses `contextsage.Message` and a parsefabric
`LanguageModel`; LangChain support is an optional integration.

Read the [quickstart](https://contextsage.readthedocs.io/en/latest/getting-started/quickstart/)
and [API reference](https://contextsage.readthedocs.io/en/latest/reference/)
for signatures. The source of truth is
[`src/contextsage/`](https://github.com/smuniharish/contextsage/tree/master/src/contextsage),
the runnable [examples](https://github.com/smuniharish/contextsage/tree/master/examples),
and [tests](https://github.com/smuniharish/contextsage/tree/master/tests).

## Activate when

Use this skill when an agent needs a smaller live conversation history
without losing important context:

- Tool output contains large logs, JSON, tables, code or stack traces.
- A prepared history exceeds the target model's budget and needs bounded
  sequential, hierarchical or explicitly grouped reduction.
- Summaries lose identifiers, user corrections, instructions or conflicting
  values.
- A framework needs an async adapter or LangChain summarization integration.
- The application needs summary events, recovery behavior or lineage queries.

Do not treat ContextSage as retrieval, durable memory, a general document
summarizer or a replacement for the agent framework.

## Workflow

1. Check the installed ContextSage version, Python version and framework. The
   core package requires Python 3.12 or newer and does not install LangChain.
2. Select the integration boundary:
   - Use `ContextSummarizer` directly for a framework-neutral loop.
   - Install `contextsage[langchain]` for
     `contextsage.integrations.langchain`.
   - Use `contextsage-extend` to implement a custom adapter or dependency
     component.
3. Build one `ContextSageConfig`. Put the actual target and summary
   `ModelBudget` values and model-specific token counters in `BudgetConfig`,
   including provider overhead; pass the same budget twice only when both
   calls use the same model. Implement `parsefabric.LanguageModel` or use the
   optional `LangChainSummaryModel`.
4. Choose the reduction strategy and bounds in `ReductionConfig`. Sequential
   is the default; hierarchical and caller-assigned grouped reduction are
   opt-in. Mark exact requirements with `ProtectedSpan`,
   `ReductionConfig.protected_texts` or `SummarizationRequest.protected_texts`.
5. Preserve lineage, group IDs and protected spans in framework messages or
   checkpoint metadata. Pass the same `thread_id` (and `graph_id`, if set) in
   `SummarizationRequest`, `LineageQuery` and `LineageDeletion`; requests
   without a `thread_id` record no provenance links.
6. Add a scripted-model test for the representative history and failure
   cases. Run the focused tests and relevant package checks.

## Core usage

Construct the engine from one config, convert native messages with
`FrameworkAdapter`, and use the history the engine returns:

```python
from contextsage import SummarizationRequest


async def summarize_turn(engine, messages, thread_id):
    result = await engine.summarize(
        SummarizationRequest(messages=messages, thread_id=thread_id),
    )
    return list(result.messages)
```

`engine` is a `ContextSummarizer(config)`, used as an async context manager
or closed with `aclose()`. `result.changed` is `False` and `result.event` is
`None` when no trigger fires; otherwise `result.messages` is the complete
replacement history and `result.event` is a content-free
`SummarizationEvent`.

## Configuration guide

| Need | Use |
| --- | --- |
| Trigger | `ReductionConfig(trigger=...)`: `("tokens", n)`, `("messages", n)`, a conjunction mapping, or a list of alternatives |
| Model budgets | `BudgetConfig(target=..., summary=..., target_counter=..., summary_counter=...)` with `ModelBudget` |
| Overflow strategy | `ReductionConfig(strategy=...)`: `SequentialReduction`, `HierarchicalReduction`, or `GroupedReduction(GroupedReductionConfig(...))` |
| Bound model work | `max_model_calls`, `max_concurrency`, and optionally `max_chunk_tokens` on `ReductionConfig` |
| Keep recent context | `ReductionConfig(keep=...)`: message count, token count, or context-window fraction; explicit keep is hard unless `adaptive_keep=True` |
| Protect exact text | `ProtectedSpan` or `protected_texts`, including across lineage |
| Group by task or source | `Message.group_id` or `GroupingPolicy`; grouped ordering is explicit |
| Preserve domain identifiers | `AnalysisConfig(identifier_patterns=[*DEFAULT_IDENTIFIER_PATTERNS, ...])` |
| Change content parsing | `AnalysisConfig(parsing=ParsingOptions(...))` and parsefabric extension points |
| Change preservation behavior | `AnalysisConfig(policy=...)`: a built-in policy or `PreservationPolicy` ABC |
| Count model tokens | `TokenCounter` ABC or parsefabric `Tokenizer` through `TokenizerTokenCounter(TokenizerTokenCounterConfig(tokenizer=...))` |
| Export events | `ContextSageConfig(sink=...)`: `EventSink`, `CompositeEventSink`, or `OpenTelemetryEventSink` |
| Persist lineage | Register an agxai `ProvenanceStore` on an `XAIRuntime` passed as `ContextSageConfig(runtime=...)` |

Use `ContextSummarizer.prepare()` during startup when parsing resources must
be validated before traffic. Keep cancellation propagation intact. List
framework control-flow exception types in `ContextSageConfig.propagate_errors`;
ordinary model failures and unsatisfiable constraints raise `ReductionError`
instead of silently trimming the history. Invalid configuration or requests
raise `ConfigurationError`.

## LangChain integration

Install `contextsage[langchain]` and import
`IntelligentSummarizationMiddleware` and `LangChainMiddlewareConfig` from
`contextsage.integrations.langchain`. Construct the middleware from
`LangChainMiddlewareConfig(context=ContextSageConfig(...))` and use it in
LangChain agent middleware; close it with `aclose()`. The integration adapts
native messages, summary-model calls, token counting and framework
control-flow errors.

For Deep Agents or LangGraph Swarm, inspect the installed versions and follow
their documented middleware APIs. Do not assume framework-specific setup
that is not shown in the current examples:
[LangChain](https://github.com/smuniharish/contextsage/blob/master/examples/langchain_agent.py),
[Deep Agent](https://github.com/smuniharish/contextsage/blob/master/examples/deep_agent.py),
[swarm](https://github.com/smuniharish/contextsage/blob/master/examples/swarm.py).

## Rules

- Keep application integration asynchronous and framework-specific code at
  the adapter boundary.
- Do not infer public arguments from private modules; use the API reference.
- Fact, tool-relationship and exact-text validation is always on; do not
  bypass it with a post-processing step that drops content.
- Do not log message content or use conversation IDs as metric labels.
- Summary providers see submitted chunks; exact protection is not redaction.
- Fit is relative to the configured counters and overhead; summaries do not
  guarantee semantic equivalence, and required text may exceed the budget.
- Store lineage metadata with checkpointed messages so later summaries can
  continue the ancestry chain.
- For a custom component, follow the `contextsage-extend` skill and subclass
  the documented ABC.

## Verify

- Test a history below and above the configured trigger.
- Assert important IDs and corrections remain in the returned history.
- Verify target and complete summary-request budgets, exact protection,
  grouping and safe failure when constraints cannot be met.
- Test summary-model failure and framework control-flow exceptions.
- Verify `SummarizationEvent` statuses and provenance queries.
- Run the repository's targeted tests, examples and type checks for the
  changed surface.

For service-backed examples, dependency inventory and operational guidance,
see the [documentation](https://contextsage.readthedocs.io/).
