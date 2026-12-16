# Configuration

`ContextSummarizer` is constructed from one immutable, validated
`ContextSageConfig`. Each public operation takes one request object and
returns one result object:

| Object | Purpose |
| --- | --- |
| `ContextSageConfig` | Long-lived model, budgets, reduction, analysis, observability and provenance settings |
| `BudgetConfig` | Target and summary `ModelBudget` values and their `TokenCounter`s |
| `ReductionConfig` | Trigger, retained window, reduction strategy, work limits, exact text and prompt |
| `AnalysisConfig` | Preservation policy, parsefabric options and identifier patterns |
| `SummarizationRequest` | One history, its provenance scope and per-call exact text |
| `SummarizationResult` | The history to use from now on and the event describing any rewrite |
| `LineageQuery` / `LineageDeletion` | Provenance lookup and deletion |

```python
from contextsage import (
    BudgetConfig,
    ContextSageConfig,
    ContextSummarizer,
    ModelBudget,
    ReductionConfig,
    SummarizationRequest,
    TokenizerTokenCounter,
)


async def summarize_history(model, messages):
    counter = TokenizerTokenCounter()
    config = ContextSageConfig(
        model=model,
        budget=BudgetConfig(
            target=ModelBudget(128_000, overhead_tokens=2_000, safety_margin=0.1),
            summary=ModelBudget(64_000, overhead_tokens=1_000, safety_margin=0.1),
            target_counter=counter,
            summary_counter=counter,
        ),
        reduction=ReductionConfig(trigger=("tokens", 100_000), keep=("messages", 20)),
    )
    async with ContextSummarizer(config) as summarizer:
        return await summarizer.summarize(
            SummarizationRequest(messages=messages, thread_id="thread-42")
        )
```

These numbers are illustrative, not model-capacity claims. Every object
validates its fields when it is created and raises `ConfigurationError` (a
`ValueError`) with the offending field name. All model and engine operations
are asynchronous. Use the context manager, or `await summarizer.aclose()`, to
release resources owned by the summarizer.

## Triggers and retained context

`ReductionConfig.trigger` accepts one threshold, a conjunction, or a
disjunction:

```python
("tokens", 8_000)  # one threshold
{"tokens": 8_000, "messages": 12}  # every condition must hold
[("tokens", 8_000), ("messages", 40)]  # either condition may hold
```

Threshold units are `tokens`, `messages`, and `fraction`. A fraction is of
the target budget's limit. When `trigger=None`, the engine runs when the
history exceeds the available target input budget. Actual overflow triggers
reduction even if a different configured trigger has not fired.

`keep` accepts `("messages", n)`, `("tokens", n)`, or `("fraction", f)` and
controls the recent history kept outside the summary. When omitted, up to 20
recent messages are retained, and this window may shrink on overflow. An
explicit `keep` is a hard constraint unless `adaptive_keep=True`. Leading
system messages, non-rewritable content and valid tool relationships remain
protected.

## Model budgets

`BudgetConfig` requires both models' budgets and token counters, because the
agent model and the summary model usually differ. `ModelBudget` distinguishes
an input-only limit from a combined input/output context window:

| `ModelBudget` field | Default | Purpose |
| --- | ---: | --- |
| `limit` | required | Maximum input tokens, or the combined context-window size |
| `kind` | `"input"` | `"input"` or `"context"` |
| `reserved_output_tokens` | 0 | Response tokens reserved from a combined window |
| `overhead_tokens` | 0 | Uncounted input such as provider framing or tool schemas |
| `safety_margin` | 0.0 | Fraction of `limit` kept free as a buffer |

`target_counter` counts target histories; `summary_counter` counts fully
rendered summary requests. The default `TokenizerTokenCounter` is
approximate. Guarantees are relative to the configured counters and overhead,
not an unmeasured provider tokenizer or hidden prompt.

`ReductionConfig` also bounds the work of one reduction:

| Field | Default | Purpose |
| --- | ---: | --- |
| `strategy` | `SequentialReduction()` | How oversized histories are split into passes |
| `max_chunk_tokens` | `None` | Optional limit on each source chunk |
| `max_model_calls` | 1,024 | Limit on summary-model calls per reduction |
| `max_concurrency` | 1 | Limit on simultaneous summary-model calls |
| `protected_texts` | `()` | Exact text that must survive every rewrite |
| `summary_prompt` | `DEFAULT_SUMMARY_PROMPT` | Prompt template; must contain `{messages}` |

`SummarizationRequest.protected_texts` adds exact text for one call only.
See [oversized-context reduction](oversized-context.md) for strategies,
exact text and grouping.

## Token counting and preservation

Implement `TokenCounter` for model-specific counting. `TokenizerTokenCounter`
takes a `TokenizerTokenCounterConfig` with a parsefabric `Tokenizer`, the
per-message overhead and the count-cache size. Choose a built-in `PreservationPolicy` for
`AnalysisConfig(policy=...)` or implement the `PreservationPolicy` ABC.

`AnalysisConfig.identifier_patterns` replaces the default compiled regular
expressions. To extend them, pass `[*DEFAULT_IDENTIFIER_PATTERNS, pattern]`.
Fact validation, restatement, budget, tool-structure and exact-text checks
are always enabled.

## Parsing and extension components

`AnalysisConfig(parsing=ParsingOptions(...))` forwards parsefabric's supported
customizations: patterns, routes, fenced-code parsers, code detector, JSON
codec, parser registry, lifecycle sink, execution backend, and parse
concurrency. See [content parsing](content-parsing.md).

`ContextSageConfig.sink` receives ContextSage's `SummarizationEvent`; its
default is `LoggingEventSink`. `ContextSageConfig.runtime` is your own agxai
`XAIRuntime`, with any agxai components registered on it. A sink or runtime
you supply is flushed but never closed by the summarizer. See
[observability](observability.md) and [provenance](provenance.md).

## Summary model and errors

The summary model implements parsefabric's `LanguageModel` ABC. Ordinary
model failures and unsatisfiable reduction constraints raise `ReductionError`
rather than silently discarding context. Exception types listed in
`ContextSageConfig.propagate_errors`, and cancellation, propagate unchanged.

For framework integration settings, see [integrations](integrations.md).
