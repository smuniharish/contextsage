# How it works

`ContextSummarizer.summarize` receives the full message history, oldest
first. It returns a `SummarizationResult` when it rewrites the history, or
`None` when no trigger fires and no rewrite is needed.

<figure class="diagram" markdown="span">
  ![ContextSummarizer counts tokens, evaluates the trigger, analyzes and compacts history, summarizes older messages, validates facts, and records lineage and events.](../assets/diagrams/pipeline.png){ width="720" }
  <figcaption>One asynchronous summarization call.</figcaption>
</figure>

## Processing stages

1. **Count and decide.** The configured `TokenCounter` counts the history.
   `trigger` or the available context budget determines whether to run.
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
errors; they do not produce a trimmed success. Supply exception classes in
`propagate_errors` when the framework uses them for control flow. Cancellation
is propagated. Event-sink delivery errors are logged without failing the
agent turn.

## Provenance

Each summary has a stable ID and embeds its lineage in `Message.lineage`.
`ContextSummarizer.lineage(summary_id, thread_id=...)` queries agxai for the
links back to original messages. Store the same lineage metadata when
checkpointing or adapting messages so later generations remain connected.

See [oversized-context reduction](oversized-context.md),
[architecture](../architecture.md), [provenance](provenance.md), and the
[API reference](../reference/index.md).
