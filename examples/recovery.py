"""Handle a summary-model failure without silently discarding context.

Run: python examples/recovery.py

The summary model is unavailable. ContextSage raises a `ReductionError` and
leaves the caller's original history unchanged. The application can retry,
switch to an explicitly configured alternative, or report the failure.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, override

from _shared import DEMO_BUDGET
from parsefabric import LanguageModel

from contextsage import (
    BudgetConfig,
    ContextSageConfig,
    ContextSummarizer,
    Message,
    ReductionConfig,
    ReductionError,
    SummarizationRequest,
    TokenizerTokenCounter,
    ToolCall,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from parsefabric import ChatMessage


class UnavailableModel(LanguageModel):
    """A summary model whose provider is down."""

    @override
    async def complete(self, messages: Sequence[ChatMessage]) -> str:
        raise TimeoutError("the summary model did not respond")


HISTORY = [
    Message("user", "Check order ORD-2207 for customer 812."),
    Message("assistant", "", tool_calls=(ToolCall("c1", "order_status", {}),)),
    Message("tool", "order ORD-2207: payment failed, gateway error GW-5003", tool_call_id="c1"),
    Message("assistant", "Payment for ORD-2207 failed with GW-5003."),
    Message("user", "Retry the payment."),
    Message("assistant", "", tool_calls=(ToolCall("c2", "retry_payment", {}),)),
    Message("tool", "retry accepted", tool_call_id="c2"),
]


async def main() -> None:
    try:
        async with ContextSummarizer(
            ContextSageConfig(
                model=UnavailableModel(),
                budget=BudgetConfig(
                    target=DEMO_BUDGET,
                    summary=DEMO_BUDGET,
                    target_counter=TokenizerTokenCounter(),
                    summary_counter=TokenizerTokenCounter(),
                ),
                reduction=ReductionConfig(trigger=("messages", 6), keep=("messages", 2)),
            )
        ) as summarizer:
            await summarizer.summarize(SummarizationRequest(messages=HISTORY))
    except ReductionError as error:
        print(f"Summary failed: {error}")
        print(f"Original history retained: {len(HISTORY)} messages")
    else:
        raise SystemExit("The unavailable model did not report a failure.")


if __name__ == "__main__":
    asyncio.run(main())
