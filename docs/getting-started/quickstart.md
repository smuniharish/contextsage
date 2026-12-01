# Quickstart

ContextSage accepts framework-neutral `Message` objects and an asynchronous
`parsefabric.LanguageModel`. The history below uses a scripted model so it
runs offline and prints stable output.

## Run the example

From the repository root:

```powershell
uv sync --locked --all-extras --all-groups
uv run python examples\quickstart.py
```

The script is also included below:

```python
--8<--
examples/quickstart.py
--8<--
```

Expected output:

```text
--8<-- "examples/expected/quickstart.txt"
```

## Connect your framework

Before each model call, convert the framework history to
`contextsage.Message`, then use the history the engine returns:

```python
from contextsage import SummarizationRequest


async def update_history(summarizer, messages, thread_id):
    result = await summarizer.summarize(
        SummarizationRequest(messages=messages, thread_id=thread_id)
    )
    return list(result.messages)
```

`result.changed` tells you whether a rewrite happened; when it is `False`,
`result.messages` is the unchanged history and `result.event` is `None`.

Configure `BudgetConfig(target=..., summary=...)` for the actual models. The
offline example uses illustrative budgets. The trigger defaults to the
configured target budget. Set `ReductionConfig(trigger=("tokens", n))` or
`trigger=("messages", n)` to choose another threshold; overflow is still
handled even if that trigger has not fired. `keep=("messages", n)` retains
the most recent messages outside the summary window. See
[configuration](../guide/configuration.md),
[oversized-context reduction](../guide/oversized-context.md) and the
[custom framework adapter](../guide/integrations.md#custom-frameworks).

## Use LangChain

Install `contextsage[langchain]` and add
`IntelligentSummarizationMiddleware` from
`contextsage.integrations.langchain` to a LangChain agent. The integration
adapts native messages, model calls and token counting to the same core
engine. See the [LangChain guide](../guide/integrations.md#langchain).
