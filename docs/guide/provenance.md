# Provenance and lineage

Each summary has an ID, a generation number, source-summary IDs and the facts
and exact protected text that later summaries must retain. `Message.lineage`
carries this information with the message, so it remains available when agent
state is checkpointed. Treat lineage and checkpoints as sensitive content.

<figure class="diagram" markdown="span">
  ![Messages and earlier summaries link to each new summary, so lineage queries can walk from later summaries back to original messages.](../assets/diagrams/provenance.png){ width="720" }
  <figcaption>Lineage survives successive summary generations.</figcaption>
</figure>

The engine writes agxai `ProvenanceLink` records for intermediate as well as
final summaries. Use a thread ID consistently when
summarizing and querying:

```python
async def summarize_and_trace(summarizer, messages):
    result = await summarizer.summarize(messages, thread_id="thread-42")
    if result is not None and result.event.summary_id is not None:
        links = await summarizer.lineage(
            result.event.summary_id,
            thread_id="thread-42",
        )
```

`delete_lineage(thread_id=...)` removes that thread's provenance links from
the configured store. The summary messages remain unchanged.

## Configure agxai storage and providers

The default runtime uses agxai's in-memory provenance store. For persistence,
provide an agxai `ProvenanceStore` when creating a runtime:

```python
async def summarize_with_store(model, store, messages, target, summary):
    runtime = create_agxai_runtime(store=store)
    async with ContextSummarizer(
        model,
        runtime=runtime,
        target_budget=target,
        summary_budget=summary,
    ) as summarizer:
        return await summarizer.summarize(messages)
```

`create_agxai_runtime` also accepts agxai configuration, a registry,
application/tenant/graph identity, plugins, custom state capture, and custom
observability, attribution, explanation, policy and capture-policy providers.
This keeps lineage interoperable with other agxai instrumentation in the
agent. See [downstream customization](integrations.md#downstream-customization)
and the [PostgreSQL example](../../examples/postgres_store.py).
