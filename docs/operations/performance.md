# Performance

The cost of a summarization depends on history size, parser configuration,
token counting, execution backend and summary-model latency. The benchmark
uses the framework-neutral asynchronous engine and a scripted model, so it
measures local processing without provider latency:

```powershell
uv run python benchmarks\bench_middleware.py
uv run python benchmarks\bench_middleware.py --smoke
uv run python benchmarks\bench_overflow.py
uv run python benchmarks\bench_overflow.py --smoke
```

The smoke mode verifies each case without making a real model call. Run the
full benchmark on the target hardware before choosing concurrency and
trigger thresholds; do not treat measurements from another machine as a
service-level guarantee.

## What contributes to latency

- **Token counting:** runs before the trigger decision. Supply a
  `TokenCounter` backed by the model's tokenizer when exact counts are
  required.
- **Parsing and analysis:** runs when a rewrite is triggered. It uses
  parsefabric's `ExecutionBackend`; the default backend keeps CPU work off the
  event loop.
- **Model and persistence calls:** summary generation and agxai provenance
  writes are awaited and depend on your configured providers and storage.
  Sequential reduction may use fewer calls but is serial; hierarchical
  reduction can run bounded concurrent calls; grouped workloads depend on
  explicit groups and prior context.
- **Event delivery:** custom event sinks run asynchronously; buffer or
  enqueue network exports if they must not add provider latency.

## Tuning

- Use `ParsingOptions(code_detector=None)` when code recognition is not
  needed.
- Adjust `ParsingOptions.max_concurrency` for parsing and the engine's
  `max_concurrency` for summary calls.
- Set `max_model_calls` and `max_chunk_tokens` according to provider quotas,
  workload size and acceptable latency.
- Tune the trigger to avoid repeatedly analyzing the full history too early.
- Prefer a model-specific `TokenCounter` when approximate counts are
  insufficient.
- Choose `keep` and summary-model input limits based on the actual task
  context.

`SummarizationEvent` reports input, prepared and output token counts,
compression ratio, latency, strategy, calls, passes and maximum request size
for production measurements. The overflow benchmark checks budget invariants
on synthetic text; it is not a prediction of provider cost or quality.
