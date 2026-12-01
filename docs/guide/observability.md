# Observability

Every rewritten history produces a content-free `SummarizationEvent` with
message and token counts, compression ratio, content kinds, preserved facts,
validation and recovery statuses, policy and latency. It also reports the
strategy, model-call and pass counts, source chunks, largest counted summary
request and whether original content remained untouched. It does not contain
message text, tool output, group labels or credentials.

## Event sinks

By default, `LoggingEventSink` writes structured events to the `contextsage`
logger. Supply an `EventSink` ABC implementation as `ContextSageConfig.sink`
to send events elsewhere:

```python
from dataclasses import replace

from contextsage import ContextSummarizer, SummarizationRequest


async def summarize_with_sink(config, my_sink, messages):
    async with ContextSummarizer(replace(config, sink=my_sink)) as summarizer:
        return await summarizer.summarize(SummarizationRequest(messages=messages))
```

`EventSink.emit` is asynchronous. Optional `flush` and `close` methods can
release or drain resources; the engine logs sink errors rather than failing an
agent turn. `CompositeEventSink` forwards to multiple sinks.

Events describe successful rewrites. A `ReductionError` is raised to the
caller instead of producing a success event when reduction fails; monitor
application-level failures separately.

## OpenTelemetry

`OpenTelemetryEventSink` records the event through the OpenTelemetry API.
Install `contextsage[otel]` for the SDK and OTLP exporter, then configure the
provider/exporter in your application. ContextSage also creates spans for
summarization, analysis, model calls, validation and provenance.

The [OpenTelemetry example](https://github.com/smuniharish/contextsage/blob/master/examples/otel_export.py) sends traces and
metrics through a collector to Jaeger. The
[Prometheus example](https://github.com/smuniharish/contextsage/blob/master/examples/observability_prometheus.py) shows a
custom event sink.

## Parse lifecycle events

`ParsingOptions.sink` is separate: it receives parsefabric parsing and
execution lifecycle events. Use it when you need visibility into parser
operations as well as summary outcomes.
