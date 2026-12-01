# ContextSage

**Information-aware context summarization for AI agents.** ContextSage is
summarization middleware: it decides when a history must shrink, what must
survive verbatim, and whether a summary is safe to apply. Summarization must
be information-preserving, not merely token-reducing.

The asynchronous core works with a framework-neutral message model. Adapt
messages from any agent framework with `FrameworkAdapter`, or use the optional
LangChain integration. The core itself does not install an agent framework.

## What it does

- Parses messages into prose, JSON, logs, tables, code and stack traces.
- Compacts repetitive structured content before it reaches the summary model.
- Preserves user corrections, instructions, identifiers and conflicting facts.
- Validates the rewritten history and restores any missing required facts.
- Reduces oversized histories with sequential, hierarchical or grouped passes.
- Reports model failures and impossible constraints without silently trimming.
- Records lineage with agxai and emits content-free summary events.

## Quick look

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


async def summarize_history(summary_model, messages):
    counter = TokenizerTokenCounter()
    config = ContextSageConfig(
        model=summary_model,
        budget=BudgetConfig(
            target=ModelBudget(128_000),
            summary=ModelBudget(64_000),
            target_counter=counter,
            summary_counter=counter,
        ),
        reduction=ReductionConfig(trigger=("tokens", 100_000), keep=("messages", 20)),
    )
    async with ContextSummarizer(config) as summarizer:
        result = await summarizer.summarize(
            SummarizationRequest(messages=messages, thread_id="conversation-42")
        )
    return list(result.messages)
```

`summary_model` implements `parsefabric.LanguageModel`; `messages` is a
sequence of `contextsage.Message`. The example limits are illustrative;
configure actual model budgets, overhead and token counters. When no trigger
fires and the history fits, `result.changed` is `False` and `result.messages`
is the unchanged history. See the
[quickstart](getting-started/quickstart.md) for a complete runnable example.

## Choose an integration

| Your agent | Use |
| --- | --- |
| Any framework or a hand-written loop | `ContextSummarizer` and a `FrameworkAdapter` |
| LangChain or LangGraph | `contextsage[langchain]` and `contextsage.integrations.langchain` |
| Another framework | Implement an adapter for its message type; no core framework dependency is needed |

## Downstream extension points

ContextSage exposes the customization offered by its dependencies:

- **parsefabric:** model and tokenizer abstractions, parsing patterns and
  parsers, registries, fenced-code routes, code detection, JSON codecs,
  lifecycle sinks and execution backends.
- **agxai:** provenance stores, observability, attribution, explanation and
  policy providers, capture policies, runtime settings, registries, plugins,
  and custom state capture.
- **ContextSage:** ABCs for framework adapters, token counters, preservation
  policies, reduction strategies, grouping and event sinks.

See [downstream customization](guide/integrations.md#downstream-customization)
for the complete component inventory and setup.

## Get started

- [Install the core or an optional integration](getting-started/installation.md).
- [Run the quickstart](getting-started/quickstart.md).
- [Configure triggers, budgets and policies](guide/configuration.md).
- [Reduce oversized histories](guide/oversized-context.md).
- [Browse examples](examples.md).
- [Read the API reference](reference/index.md).
