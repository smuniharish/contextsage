# Configuration

`ContextSummarizer` takes a `parsefabric.LanguageModel`, an explicit target
model budget, and optional policies, parsers, sinks and an agxai runtime.
Provide a separate summary-model budget whenever summarization may be needed:

```python
from contextsage import ContextSummarizer, ModelBudget


async def summarize_history(model, messages):
    async with ContextSummarizer(
        model,
        target_budget=ModelBudget(128_000, overhead_tokens=2_000, safety_margin=0.1),
        summary_budget=ModelBudget(64_000, overhead_tokens=1_000, safety_margin=0.1),
        trigger=("tokens", 100_000),
        keep=("messages", 20),
    ) as summarizer:
        return await summarizer.summarize(messages, thread_id="thread-42")
```

These numbers are illustrative, not model-capacity claims. All model and
engine operations are asynchronous. Use the context manager to close
resources owned by the summarizer.

## Triggers and retained context

`trigger` accepts one threshold, a conjunction, or a disjunction:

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

`ModelBudget` distinguishes an input-only limit from a combined
input/output context window. Account for provider framing, tool schemas,
unrepresented prompts and response tokens, and use model-specific token
counters for meaningful fit checks.

| Argument | Default | Purpose |
| --- | ---: | --- |
| `target_budget` | required unless `maximum_context_tokens` is supplied | Agent model's input or combined context budget |
| `maximum_context_tokens` | `None` | Alternative combined target-model context window |
| `reserved_output_tokens` | 4,000 | Output reservation when `maximum_context_tokens` is used |
| `safety_margin` | 0.10 | Fraction reserved when `maximum_context_tokens` is used |
| `summarization_overhead_tokens` | 2,000 | Target input overhead when `maximum_context_tokens` is used |
| `summary_budget` | `None` | Summary model's own input or combined context budget |
| `same_model_budget` | `False` | Explicitly use the target budget for the summary model |
| `max_chunk_tokens` | `None` | Optional limit on each source chunk |
| `max_model_calls` | 1,024 | Limit on summary-model calls per reduction |
| `max_concurrency` | 1 | Limit on simultaneous summary-model calls |

`summary_budget` is required before a summary-model call unless
`same_model_budget=True` or the LangChain integration can obtain a valid
summary-model input limit from its profile. A target budget is always
explicit. The convenience arguments above only apply when
`maximum_context_tokens` is used; when supplying `target_budget`, put its
reservation, overhead and safety margin in `ModelBudget` itself.

`token_counter` counts target histories, while `summary_token_counter` counts
fully rendered summary requests and defaults to `token_counter`. The default
counter is approximate. Guarantees are relative to the configured counters
and overhead, not an unmeasured provider tokenizer or hidden prompt.
See [oversized-context reduction](oversized-context.md) for strategies,
exact text and grouping.

## Token counting and preservation

Implement `TokenCounter` for model-specific counting. The default
`TokenizerTokenCounter` accepts a parsefabric `Tokenizer`. Choose a built-in
`PreservationPolicy` or implement the `PreservationPolicy` ABC.

`identifier_patterns` replaces the default compiled regular expressions. To
extend them, pass `[*DEFAULT_IDENTIFIER_PATTERNS, your_pattern]`.
`validation_enabled` controls automatic fact validation and restatement;
budget, tool-structure and explicit exact-text checks remain enabled.

## Parsing and extension components

`parsing=ParsingOptions(...)` forwards parsefabric's supported customizations:
patterns, routes, fenced-code parsers, code detector, JSON codec, parser
registry, lifecycle sink, execution backend, and parse concurrency. See
[content parsing](content-parsing.md).

`sink` receives ContextSage's `SummarizationEvent`; its default is
`LoggingEventSink`. `runtime` is an agxai `XAIRuntime`, configurable with
`create_agxai_runtime(...)`. See [observability](observability.md) and
[provenance](provenance.md).

## Summary model and errors

The summary model implements parsefabric's `LanguageModel` ABC. The prompt
must include `{messages}`. Ordinary model failures and unsatisfiable reduction
constraints raise `ReductionError` rather than silently discarding context.
Exception types in `propagate_errors` and cancellation propagate unchanged.

For framework integration arguments, see [integrations](integrations.md).
