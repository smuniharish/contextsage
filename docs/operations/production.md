# Production checklist

## Model and budget

- Choose a summary model with an asynchronous client and configure its
  connection timeout and retry behavior in the provider adapter.
- Configure separate target and summary `ModelBudget` values for the actual
  models, including output reservation where applicable, provider framing,
  tool schemas and a safety margin.
- Supply model-specific target and summary token counters. The defaults are
  approximate and cannot guarantee a provider's actual token accounting.
- Choose a trigger that leaves room for the summary request and the agent's
  next response.
- Choose whether `keep` is a hard limit or can shrink with `adaptive_keep`.
  Preserve enough recent context for the active tool exchange.
- Choose sequential, hierarchical or grouped reduction and bound model calls
  and concurrency for your latency, cost and rate limits.
- Add `identifier_patterns` for domain identifiers that must be recognized.
- Exercise the chosen `PreservationPolicy` against representative histories.

## Runtime and resources

- Use a persistent agxai `ProvenanceStore` when lineage must survive process
  restarts, and pass a `thread_id` on every request whose lineage must be
  queryable or deletable.
- Pass the same agxai runtime used by agent instrumentation when summaries
  should share its identity and provenance graph.
- Call `prepare()` during startup if code-detection resources must be
  available before requests are accepted.
- Close the summarizer with its async context manager. Close caller-owned
  runtimes, event sinks and parsefabric backends according to their owners'
  lifecycle.
- Lock the environment and install only the optional extras and provider
  packages the application uses.

## Monitoring

- Export `SummarizationEvent` through an `EventSink`; use the
  `OpenTelemetryEventSink` or implement a sink for your metrics system.
- Monitor `ReductionError`, model/provider failures and cancellations in the
  application; failed reductions do not emit a successful summary event.
- Track compression ratio, latency, preserved fact counts and
  `failed_recovered` rates, plus model calls, passes and maximum request
  tokens, without using message content as metric labels.
- Route warnings and errors from the `contextsage` logger to the application
  log pipeline.

## Privacy and validation

- Choose a summary provider and agxai storage backend that satisfy your data
  handling requirements.
- Keep message content and credentials out of custom events and logs.
- Test realistic tool output, IDs, corrections, conflicts and model failures
  using scripted models before enabling live provider calls.
- Design an explicit response for exact requirements that cannot fit. Never
  assume summaries prove semantic equivalence or provide confidentiality
  from the configured summary provider.

See [configuration](../guide/configuration.md),
[observability](../guide/observability.md) and
[security](security.md).
