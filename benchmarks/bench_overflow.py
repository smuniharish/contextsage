"""Measure native reduction on large synthetic histories.

Usage:
    python benchmarks/bench_overflow.py
    python benchmarks/bench_overflow.py --smoke

The scripted model and character counter make this an offline benchmark. It
reports actual model calls and checks both input and output budget invariants.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from typing import TYPE_CHECKING, override

from parsefabric import LanguageModel

from contextsage import (
    AnalysisConfig,
    BudgetConfig,
    ContextSageConfig,
    ContextSummarizer,
    GroupedReduction,
    HierarchicalReduction,
    Message,
    ModelBudget,
    ParsingOptions,
    ReductionConfig,
    ReductionStrategy,
    SequentialReduction,
    SummarizationRequest,
    TokenCounter,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from parsefabric import ChatMessage


class CharacterCounter(TokenCounter):
    """Use one synthetic token per character."""

    @override
    async def count(self, messages: Sequence[Message]) -> int:
        return sum(len(message.content) for message in messages)


class ScriptedModel(LanguageModel):
    """Count requests and provide a deterministic summary."""

    def __init__(self) -> None:
        self.requests = 0

    @override
    async def complete(self, messages: Sequence[ChatMessage]) -> str:
        self.requests += 1
        return "Condensed context."


async def measure(strategy: ReductionStrategy, size: int, summary_limit: int) -> None:
    """Run one strategy and verify its measured budgets."""
    messages = [
        Message("user", "narrative " * (size // 80), group_id=group, id=f"source-{index}")
        for index, group in enumerate(("A", "B", "A", "B", "A", "B", "A", "B"))
    ]
    counter = CharacterCounter()
    target = ModelBudget(sum(len(message.content) for message in messages) // 2)
    summary = ModelBudget(summary_limit)
    model = ScriptedModel()
    started = time.perf_counter()
    async with ContextSummarizer(
        ContextSageConfig(
            model=model,
            budget=BudgetConfig(
                target=target, summary=summary, target_counter=counter, summary_counter=counter
            ),
            reduction=ReductionConfig(
                strategy=strategy,
                summary_prompt="Summarize:\n{messages}",
                max_model_calls=10_000,
                max_concurrency=2,
            ),
            analysis=AnalysisConfig(parsing=ParsingOptions(code_detector=None)),
        )
    ) as engine:
        result = await engine.summarize(SummarizationRequest(messages=messages))
    if result.event is None:
        raise RuntimeError("The benchmark history did not require reduction.")
    if result.event.output_tokens > target.available_tokens:
        raise RuntimeError("The benchmark exceeded the final input budget.")
    if result.event.max_request_tokens > summary.available_tokens:
        raise RuntimeError("The benchmark exceeded the summary request budget.")
    if model.requests != result.event.model_calls:
        raise RuntimeError("The recorded call count did not match the model.")
    elapsed = time.perf_counter() - started
    print(
        f"{strategy.name:<24} input={result.event.input_tokens:>8} "
        f"output={result.event.output_tokens:>8} calls={model.requests:>4} "
        f"seconds={elapsed:.3f}"
    )


async def run(smoke: bool) -> None:
    """Run all three reduction strategies."""
    size, summary_limit = (24_000, 4_000) if smoke else (1_000_000, 20_000)
    for strategy in (SequentialReduction(), HierarchicalReduction(), GroupedReduction()):
        await measure(strategy, size, summary_limit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true", help="run a small synthetic history")
    asyncio.run(run(parser.parse_args().smoke))
