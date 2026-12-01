"""Trace a summary of a summary back to the original messages.

Run: python examples/provenance.py

Every summary is linked to the messages it replaced in an agxai provenance
store (in memory here; see ``postgres_store.py`` for a durable one). After two
rounds of summarization, the lineage of the latest summary reaches back
through the first summary to the original messages.
"""

from __future__ import annotations

import asyncio

from _shared import DEMO_BUDGET, ScriptedModel

from contextsage import (
    BudgetConfig,
    ContextSageConfig,
    ContextSummarizer,
    LineageQuery,
    Message,
    ReductionConfig,
    SummarizationEvent,
    SummarizationRequest,
    TokenizerTokenCounter,
)

THREAD = "shipments"


def turn(index: int) -> list[Message]:
    """One question about a shipment and its answer."""
    return [
        Message("user", f"Question {index} about shipment SHP-{index:03d}.", id=f"user-{index}"),
        Message("assistant", f"Answer {index}.", id=f"assistant-{index}"),
    ]


async def summarize(summarizer: ContextSummarizer, history: list[Message]) -> SummarizationEvent:
    result = await summarizer.summarize(SummarizationRequest(messages=history, thread_id=THREAD))
    if result.event is None:
        raise SystemExit("The history did not trigger summarization.")
    history[:] = result.messages
    return result.event


async def main() -> None:
    async with ContextSummarizer(
        ContextSageConfig(
            model=ScriptedModel("Summary of the shipment discussion."),
            budget=BudgetConfig(
                target=DEMO_BUDGET,
                summary=DEMO_BUDGET,
                target_counter=TokenizerTokenCounter(),
                summary_counter=TokenizerTokenCounter(),
            ),
            reduction=ReductionConfig(trigger=("messages", 5), keep=("messages", 2)),
        )
    ) as summarizer:
        history = turn(1) + turn(2) + turn(3)
        first = await summarize(summarizer, history)
        history += turn(4) + turn(5)
        latest = await summarize(summarizer, history)
        if first.summary_id is None or latest.summary_id is None:
            raise SystemExit("A run did not write a summary.")
        links = await summarizer.lineage(
            LineageQuery(summary_id=latest.summary_id, thread_id=THREAD)
        )

    names = {first.summary_id: "summary-1", latest.summary_id: "summary-2"}
    print(f"summary-2 is generation {latest.generation}")
    for link in links:
        source_id, target_id = str(link.source_id), str(link.target_id)
        for value in (source_id, target_id):
            if value.startswith("contextsage-summary-") and value not in names:
                names[value] = f"intermediate-{len(names) - 1}"
        source = names.get(source_id, source_id)
        target = names.get(target_id, target_id)
        print(f"  {source} -> {target} ({link.relation})")


if __name__ == "__main__":
    asyncio.run(main())
