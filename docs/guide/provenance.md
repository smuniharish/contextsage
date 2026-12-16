# Provenance and lineage

Each summary has an ID, a generation number, source-summary IDs and the facts
and exact protected text that later summaries must retain. `Message.lineage`
carries this information with the message, so it remains available when agent
state is checkpointed. Treat lineage and checkpoints as sensitive content.
Lineage describes only the content a summary replaces: context supplied to the
model as a reference, such as grouped-reduction dependencies, is never
recorded as an ancestor.

<figure class="diagram" markdown="span">
  ![Messages and earlier summaries link to each new summary, so lineage queries can walk from later summaries back to original messages.](../assets/diagrams/provenance.png){ width="720" }
  <figcaption>Lineage survives successive summary generations.</figcaption>
</figure>

The engine writes agxai `ProvenanceLink` records for intermediate as well as
final summaries. Links are scoped to the runtime's application and tenant,
the graph (`graph_id`, defaulting to the runtime's graph) and the thread, so
two graphs that reuse a thread ID never see or delete each other's lineage.
Use the same thread and graph IDs when summarizing, querying and deleting:

```python
from contextsage import LineageDeletion, LineageQuery, SummarizationRequest


async def summarize_and_trace(summarizer, messages):
    result = await summarizer.summarize(
        SummarizationRequest(messages=messages, thread_id="thread-42")
    )
    if result.event is None or result.event.summary_id is None:
        return ()
    links = await summarizer.lineage(
        LineageQuery(summary_id=result.event.summary_id, thread_id="thread-42")
    )
    await summarizer.delete_lineage(LineageDeletion(thread_id="thread-42"))
    return links
```

`delete_lineage(LineageDeletion(thread_id=..., graph_id=...))` removes that
thread's provenance links from the configured store and returns how many were
removed. The summary messages remain unchanged.

A request without a `thread_id` writes no provenance links, because no later
lookup or deletion could address them without affecting other conversations.
Its summaries still carry `Message.lineage`, and inside an instrumented agxai
run each summary is still recorded as a memory write of that run.

## Configure agxai storage and providers

The default runtime uses agxai's in-memory provenance store. For persistence
or any other agxai customization, create your own `agxai.XAIRuntime`,
register components on it, and pass it as `ContextSageConfig.runtime`:

```python
from dataclasses import replace

from agxai import XAIConfig, XAIRuntime

from contextsage import ContextSummarizer, SummarizationRequest


async def summarize_with_store(config, store, messages):
    runtime = XAIRuntime(XAIConfig(application_id="support-agent"))
    runtime.register(store)
    try:
        async with ContextSummarizer(replace(config, runtime=runtime)) as summarizer:
            return await summarizer.summarize(
                SummarizationRequest(messages=messages, thread_id="thread-42")
            )
    finally:
        await runtime.close()
```

A runtime you supply is flushed but never closed by the summarizer, so it can
be shared with other agxai instrumentation in the agent. Its `XAIConfig`
sets the application/tenant/graph identity and state capture; plugins and
custom observability, attribution, explanation, policy and capture-policy
providers are added to the runtime. See
[downstream customization](integrations.md#downstream-customization) and the
[PostgreSQL example](https://github.com/smuniharish/contextsage/blob/master/examples/postgres_store.py).
