<p align="center">
  <img src="https://raw.githubusercontent.com/smuniharish/contextsage/master/docs/assets/logo.svg" alt="ContextSage logo" width="96">
</p>

<h1 align="center">ContextSage</h1>

<p align="center">
  <a href="https://pypi.org/project/contextsage/"><img src="https://img.shields.io/pypi/v/contextsage" alt="PyPI"></a>
  <a href="https://pypi.org/project/contextsage/"><img src="https://img.shields.io/pypi/pyversions/contextsage" alt="Python versions"></a>
  <a href="https://github.com/smuniharish/contextsage/actions/workflows/ci.yml"><img src="https://github.com/smuniharish/contextsage/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://contextsage.readthedocs.io/"><img src="https://img.shields.io/readthedocs/contextsage" alt="Documentation"></a>
  <a href="https://github.com/smuniharish/contextsage/blob/master/LICENSE"><img src="https://img.shields.io/pypi/l/contextsage" alt="License"></a>
</p>

**Information-aware context summarization for AI agents.** ContextSage is
summarization middleware that decides *when* a history must shrink, *what*
must survive verbatim, and *whether* a summary is safe to apply. It parses
heterogeneous context (conversation, tool calls and results, JSON, logs,
code, SQL, search results), compacts repetitive material, has your summary
model write the summary, validates that selected facts and tool relationships
survived, and records provenance. Its asynchronous core uses a neutral message
model and works with any agent framework.

Summarization must be information-preserving, not merely token-reducing:
when validation or reduction cannot be made safe, ContextSage keeps or
restores the original content instead of silently dropping it.

## Install

```bash
pip install contextsage
```

Install optional integrations only when you use them:

```bash
pip install "contextsage[langchain]"  # LangChain and LangGraph
pip install "contextsage[otel]"       # OpenTelemetry SDK and OTLP exporter
pip install "contextsage[all]"        # both optional integrations
```

The core requires Python 3.12 or newer and does not install an agent framework.

## Framework-neutral quickstart

Implement `parsefabric.LanguageModel` with your summary provider, convert your
framework's history to `contextsage.Message`, then call the async engine before
the next model turn. Long-lived settings go in one `ContextSageConfig`; each
call takes one `SummarizationRequest` and returns one `SummarizationResult`:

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
            target=ModelBudget(128_000, overhead_tokens=2_000, safety_margin=0.1),
            summary=ModelBudget(64_000),
            target_counter=counter,
            summary_counter=counter,
        ),
        reduction=ReductionConfig(trigger=("tokens", 100_000), keep=("messages", 20)),
    )
    async with ContextSummarizer(config) as engine:
        result = await engine.summarize(
            SummarizationRequest(messages=messages, thread_id="conversation-42")
        )
    return list(result.messages) if result.changed else list(messages)
```

The engine parses text and structured content, compacts repetitive material,
preserves facts such as identifiers and corrections, validates the result,
and records lineage. If the history does not meet the trigger,
`result.changed` is `False` and the history is returned unchanged. See the
runnable [quickstart](examples/quickstart.py) and the
[core concepts](docs/guide/how-it-works.md).

The budgets above are illustrative: configure the actual agent and summary
model limits, provider overhead, and model-specific token counters (the
default `TokenizerTokenCounter` is approximate). If compaction is not enough,
ContextSage can reduce oversized context using sequential, hierarchical, or
explicitly grouped passes. It raises `ReductionError` when the configured
constraints cannot be met safely. Validation is deterministic and checks
selected facts and tool pairing, not semantic equivalence; protect exact text
and choose a trusted provider when needed. See
[oversized-context reduction](docs/guide/oversized-context.md).

## Integrations

The optional LangChain integration wraps the same core engine as an agent
middleware:

```python
from contextsage import BudgetConfig, ContextSageConfig, ModelBudget, ReductionConfig
from contextsage.integrations.langchain import (
    IntelligentSummarizationMiddleware,
    LangChainMiddlewareConfig,
    LangChainSummaryModel,
    LangChainTokenCounter,
)


def make_middleware(summary_model):
    counter = LangChainTokenCounter()
    return IntelligentSummarizationMiddleware(
        LangChainMiddlewareConfig(
            context=ContextSageConfig(
                model=LangChainSummaryModel(summary_model),
                budget=BudgetConfig(
                    target=ModelBudget(128_000),
                    summary=ModelBudget(64_000),
                    target_counter=counter,
                    summary_counter=counter,
                ),
                reduction=ReductionConfig(
                    trigger=("tokens", 100_000),
                    keep=("messages", 20),
                ),
            )
        )
    )
```

Or implement `FrameworkAdapter` for your framework's message type. The
adapter maps between native messages and the neutral `Message` model; no
framework dependency is needed by the core. See the [LangChain integration](docs/guide/integrations.md)
and [custom framework example](examples/custom_framework.py).

## Downstream customization

ContextSage exposes the extension points of its dependencies rather than
restricting them to built-in choices:

| Package | Customizable components |
| --- | --- |
| [parsefabric](https://pypi.org/project/parsefabric/) | `LanguageModel`, tokenizers, line patterns, parsers and registries, fenced-code routes, code detection, JSON codec, lifecycle sink, and execution backend. |
| [agxai](https://pypi.org/project/agxai/) | `ProvenanceStore`, observability, attribution, explanation and policy providers, capture policy, runtime configuration, registry, plugins, and custom state capture. |
| OpenTelemetry | Use the built-in event sink and SDK/exporters, or supply an `EventSink` for your telemetry platform. |
| LangChain (optional) | Supply a chat model, token counter, and `LangChainAdapter` to the integration. |

Configure parsefabric through `AnalysisConfig(parsing=ParsingOptions(...))`
and agxai by passing your own `agxai.XAIRuntime` as
`ContextSageConfig(runtime=...)`. The
[downstream customization example](examples/downstream_customization.py)
demonstrates custom components from both packages.

## Examples and documentation

The [examples](examples/README.md) include framework adapters, LangChain,
PostgreSQL provenance, OpenTelemetry, Prometheus, native reduction, custom
parsing, policies, and safe failure. Scripted examples run without API keys and their output is
verified in CI. The
[documentation site](https://contextsage.readthedocs.io/) includes
installation, configuration, integration guides, operations guidance and the
[API reference](https://contextsage.readthedocs.io/en/latest/reference/).

ContextSage also publishes an [Agent Skill](contextsage-skills/README.md) for
coding agents that need to integrate or extend the package.

## Development

```bash
uv sync --locked --all-extras --all-groups
uv run pytest
uv run ruff check .
uv run pyrefly check
```

See [contributing](CONTRIBUTING.md) and [testing](docs/development/testing.md).
ContextSage is licensed under the [Apache License 2.0](LICENSE).
