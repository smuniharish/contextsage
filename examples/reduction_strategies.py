"""Compare sequential, hierarchical and grouped oversized-context reduction.

Run: python examples/reduction_strategies.py

The character counter makes the example's artificial budgets easy to verify.
Use model-specific tokenizers and actual model limits in an application.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, override

from _shared import ScriptedModel

from contextsage import (
    ContextSummarizer,
    GroupedReduction,
    HierarchicalReduction,
    Message,
    ModelBudget,
    ParsingOptions,
    ProtectedSpan,
    SequentialReduction,
    TokenCounter,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


class CharacterCounter(TokenCounter):
    """Count characters so the sample budget is deterministic."""

    @override
    async def count(self, messages: Sequence[Message]) -> int:
        return sum(len(message.content) for message in messages)


async def main() -> None:
    protected = "PIN=007"
    messages = [
        Message(
            "user",
            (f"{protected} " if index == 0 else "") + f"{group} " + "detail " * 35,
            id=f"source-{index}",
            group_id=group,
            protected_spans=(ProtectedSpan(0, len(protected)),) if index == 0 else (),
        )
        for index, group in enumerate(("A", "B", "A", "B", "A", "B"))
    ]
    counter = CharacterCounter()
    target = ModelBudget(750)
    summary = ModelBudget(900)
    for strategy in (SequentialReduction(), HierarchicalReduction(), GroupedReduction()):
        async with ContextSummarizer(
            ScriptedModel("Concise summary."),
            target_budget=target,
            summary_budget=summary,
            token_counter=counter,
            strategy=strategy,
            summary_prompt="Summarize:\n{messages}",
            parsing=ParsingOptions(code_detector=None),
            validation_enabled=False,
            max_concurrency=2,
        ) as engine:
            result = await engine.summarize(messages)
        if result is None:
            raise SystemExit("The history did not exceed the target budget.")
        if result.event.output_tokens > target.available_tokens:
            raise SystemExit("The rewritten history exceeded the target budget.")
        if not any(protected in message.content for message in result.messages):
            raise SystemExit("The exact protected text was lost.")
        print(
            f"{strategy.name}: calls={result.event.model_calls}, "
            f"tokens={result.event.input_tokens}->{result.event.output_tokens}, "
            f"exact text retained=yes"
        )


if __name__ == "__main__":
    asyncio.run(main())
