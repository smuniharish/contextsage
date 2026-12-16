# Oversized-context reduction

Deterministic compaction may leave a history larger than the agent model can
accept. ContextSage can then reduce prepared content through multiple bounded
summary calls. It checks each fully rendered request against the summary
model's budget and checks the final history against the target model's budget.

The budgets and counters belong to the application. The default token counter
is approximate: use model-specific target and summary counters and account
for provider framing, tool schemas, uncounted prompts and output reservation.
Any fit guarantee is relative to that configuration.

## Choose a strategy

| Strategy | Behavior | When to consider it |
| --- | --- | --- |
| `SequentialReduction` | Folds a chronological prefix into a summary and stops when the summary plus untouched suffix fits. | Default for conversations where retaining the latest unmodified context matters. |
| `HierarchicalReduction` | Summarizes chunks and merges summaries through bounded levels. | Large inputs where concurrent summary calls are appropriate. |
| `GroupedReduction` | Reduces caller-defined task, source or section groups. | Mixed workflows with reliable group membership. |

For example:

```python
from contextsage import (
    BudgetConfig,
    ContextSageConfig,
    ContextSummarizer,
    HierarchicalReduction,
    ModelBudget,
    ReductionConfig,
    SummarizationRequest,
    TokenizerTokenCounter,
)


async def summarize_large_history(model, messages):
    counter = TokenizerTokenCounter()
    config = ContextSageConfig(
        model=model,
        budget=BudgetConfig(
            target=ModelBudget(128_000, overhead_tokens=2_000, safety_margin=0.1),
            summary=ModelBudget(64_000, overhead_tokens=1_000, safety_margin=0.1),
            target_counter=counter,
            summary_counter=counter,
        ),
        reduction=ReductionConfig(
            strategy=HierarchicalReduction(), max_model_calls=128, max_concurrency=4
        ),
    )
    async with ContextSummarizer(config) as engine:
        return await engine.summarize(
            SummarizationRequest(messages=messages, thread_id="thread-42")
        )
```

The example budgets are illustrative. `max_model_calls` limits the total
summary calls for one reduction, including retries, and `max_concurrency`
limits simultaneous calls. `max_chunk_tokens` can additionally limit source
chunk size. Sequential reduction packs adjacent short messages into bounded
chunks without crossing protected anchors or the retained window. It is used
when `strategy` is omitted.
`SummarizationEvent` reports the strategy, calls, passes, source-chunk count,
largest counted request and whether original content remained untouched.

An omitted `keep` defaults to up to 20 recent messages and may adapt on
overflow. An explicit `keep` remains a hard constraint unless
`adaptive_keep=True`. System messages, non-rewritable content and valid tool
relationships remain protected.

## Protect exact text

Automatically selected facts are useful but cannot identify every important
value or guarantee semantic equivalence. Mark critical passages explicitly:

```python
from contextsage import Message, ProtectedSpan

message = Message(
    "user",
    "PIN=007 must remain unchanged.",
    protected_spans=(ProtectedSpan(0, 7),),
)
```

Spans use zero-based, half-open character offsets. You can instead provide
`protected_texts=("PIN=007",)` on `ReductionConfig` (every call) or on
`SummarizationRequest` (one call); each specified string must appear in that
history. Exact requirements are checked without case or whitespace
normalization. They remain attached to
messages or summary lineage across later reductions and checkpoints.

Preserving the exact text does not guarantee surrounding meaning or resolve
contradictions. If mandatory text and other protected content cannot fit,
ContextSage raises `ReductionError`; it does not silently discard them.
Protect only what is needed and perform domain-specific validation.

## Group related content

Assign groups explicitly; ContextSage does not infer task membership:

```python
from contextsage import GroupedReduction, GroupedReductionConfig, Message

messages = [
    Message("user", "Review the order.", group_id="orders"),
    Message("user", "Check the invoice.", group_id="billing"),
]
config = GroupedReductionConfig(dependencies={"billing": ["orders"]})
strategy = GroupedReduction(config)
```

Pass `strategy` as `ReductionConfig(strategy=...)`. By default, `MessageGrouping` uses
`Message.group_id` and preserves contiguous timeline runs. A custom
`GroupingPolicy` can assign ranges instead. Unassigned content is retained.
Prior context from the same group is carried; `dependencies` identifies
additional prior group context. Future content is not supplied to an earlier
timeline run. Dependency context is shown to the summarization model only: it
never appears in a group summary's source IDs, source-summary IDs, generation,
facts or lineage, so each group's ancestry stays its own.

`GroupedReduction(GroupedReductionConfig(inner=HierarchicalReduction()))` uses
hierarchical reduction within groups. `GroupedReductionConfig(order="grouped")`
explicitly opts into group-oriented assembly,
which can reorder noncontiguous runs; use it only if the application can
tolerate that change in chronology.

## Privacy and failure handling

The configured summary provider receives the chunks selected for its calls,
including protected content. Exact protection is not redaction. Summary
lineage and checkpoint metadata can contain protected text and should be
handled like the conversation itself.

Coverage means prepared source material was retained or presented to a
summary request; it does not prove that the model preserved every semantic
detail. Compaction policy may already have condensed repetitive material
before reduction. Analysis and model failures, exhausted call limits, invalid
tool relationships and impossible budgets fail explicitly. Keep the original
history and choose an application-approved retry, alternate model or user
response rather than sending an oversized original to the target model.

Run the [strategy example](https://github.com/smuniharish/contextsage/blob/master/examples/reduction_strategies.py) for all
three options. See [validation and recovery](validation-recovery.md) and
[security](../operations/security.md) for operational constraints.
