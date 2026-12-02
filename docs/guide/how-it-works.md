# How it works

`ContextSummarizer.summarize` receives one `SummarizationRequest` with the
full message history, oldest first. It always returns a `SummarizationResult`:
`changed` is `True` when the history was rewritten, and `False` (with
`event=None` and the unchanged messages) when no trigger fires.

ContextSage adds the decisions around summarization: whether it is needed,
what must stay verbatim, which content needs specialized preparation, how
oversized input is split into bounded model calls, and whether the result is
safe to apply. The summary text itself is written by your summary model. See
[what ContextSage reuses from LangChain](integrations.md#what-contextsage-reuses-from-langchain).

<figure class="diagram" markdown="span">
  ![The summarizer returns either no change or a rewritten history with an event.](../assets/diagrams/pipeline.png){ width="720" }
  <figcaption>One asynchronous summarization call.</figcaption>
</figure>

## Summarization

1. **Count and decide.** The configured target `TokenCounter` counts the
   history. `ReductionConfig.trigger` or the available target budget
   determines whether to run.
2. **Parse and analyze.** parsefabric identifies content units such as prose,
   JSON, logs, tables, code and stack traces. ContextSage scores units,
   identifies facts to preserve, and tracks tool-call relationships.
3. **Compact.** Repetitive structured content is compacted deterministically
   according to the active `PreservationPolicy`.
4. **Reduce.** The selected strategy sends bounded chunks to the configured
   `LanguageModel` until the target budget fits. Sequential reduction stops
   when its summary and untouched suffix fit; hierarchical and grouped
   reduction are optional.
5. **Validate.** Selected facts can be restated. Exact protected text, tool
   relationships and the final target budget are checked before returning.
6. **Record and report.** Summary lineage is written through agxai's
   `ProvenanceStore`, and a content-free `SummarizationEvent` is delivered to
   the configured sink.

## Async execution

All engine operations are asynchronous. Parsing and analysis run through a
parsefabric `ExecutionBackend`, which defaults to a worker thread so CPU-bound
work does not block the event loop. A caller-supplied backend remains owned by
the caller and must be shut down by that owner. Summary-model and persistence
calls are awaited directly.

## Results and failures

The `SummarizationResult` contains the complete replacement history and its
event. Use the returned messages as the next history; they include unchanged
messages as well as any summaries and restored facts.

Model failures, analysis failures and unsatisfiable constraints surface as
errors; they do not produce a trimmed success. The input history is never
modified, so a failed or cancelled call leaves the caller's original history
intact. Supply exception classes in `ContextSageConfig.propagate_errors` when
the framework uses them for control flow. Cancellation is propagated.
Event-sink delivery errors are logged without failing the agent turn.

## Provenance

Each summary has a stable ID and embeds its lineage in `Message.lineage`.
`ContextSummarizer.lineage(LineageQuery(summary_id=..., thread_id=...))`
queries agxai for the
links back to original messages. Links are recorded only for requests with a
`thread_id` and are scoped to that thread and its graph. Store the same lineage
metadata when
checkpointing or adapting messages so later generations remain connected.

See [oversized-context reduction](oversized-context.md),
[architecture](../architecture.md), [provenance](provenance.md), and the
[API reference](../reference/index.md).
