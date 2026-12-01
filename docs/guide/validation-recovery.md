# Validation and recovery

ContextSage checks that selected facts and exact protected text remain in a
rewritten history, that tool results remain paired with their calls, and that
the result fits the target budget.

<figure class="diagram" markdown="span">
  ![Validation restores missing facts, verifies exact text and tool relationships, and raises on unsafe reduction or model failure.](../assets/diagrams/validation-recovery.png){ width="720" }
  <figcaption>Unsafe results fail explicitly rather than silently dropping context.</figcaption>
</figure>

## Fact and exact-text validation

Automatically selected facts include user corrections and instructions,
identifiers in important content, and detected contradictions. If a
selected fact is missing, ContextSage can restate it and report
`failed_recovered` with `restated_facts`. Lineage carries requirements into
later generations.

Use `ProtectedSpan`, `ReductionConfig.protected_texts`, or
`SummarizationRequest.protected_texts` for strings that must remain exactly
as supplied. Exact matching is case- and whitespace-sensitive. Fact
validation, target and summary budgets, tool relationships and exact-text
checks are always enforced.

These checks do not prove semantic equivalence, detect every important fact,
or guarantee that a model has maintained relationships between statements.
Validate task-specific meaning separately.

## Failures and impossible constraints

Model failures, unsafe tool histories, insufficient budget, exhausted call
limits and inability to preserve required text raise `ReductionError`.
The original history remains with the caller; do not send an oversized
original to the target model without a deliberate alternative. The application
can retry, use a different approved model or budget, or report the failure.
It must not assume a failed call emitted a successful summarization event.

Exception types in `ContextSageConfig.propagate_errors` (for example a
framework's control-flow exceptions) and cancellation propagate unchanged.
Cancellation never leaves a partially applied rewrite: the caller keeps its
original history.

## Observe successful outcomes

`SummarizationEvent.validation_status` is `passed` or `failed_recovered`.
`recovery_status` is `none_needed` or `restated_facts`. Track
reduction failures separately in the application and monitor successful
events with [observability](observability.md).

See the [recovery example](https://github.com/smuniharish/contextsage/blob/master/examples/recovery.py) and the
[event reference](../reference/index.md#configuration-and-events).
