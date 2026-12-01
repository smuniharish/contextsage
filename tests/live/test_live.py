"""End-to-end checks against a real OpenAI-compatible chat model.

Deselected by default; run them with ``pytest -m live``. They need the
``CONTEXTSAGE_LLM_*`` environment variables, or a ``.env`` file, described in
``.env.example``. They skip without a provider key and require an explicit
input budget when a provider is configured.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, override

import pytest
from _shared import chat_model, live_budget
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from contextsage import (
    AnalysisConfig,
    BudgetConfig,
    ContextSageConfig,
    ContextSummarizer,
    EventSink,
    GroupedReduction,
    HierarchicalReduction,
    Message,
    ModelBudget,
    ProtectedSpan,
    ReductionConfig,
    SequentialReduction,
    SummarizationEvent,
    SummarizationRequest,
    TokenCounter,
    TokenizerTokenCounter,
)
from contextsage.integrations.langchain import (
    IntelligentSummarizationMiddleware,
    LangChainAdapter,
    LangChainMiddlewareConfig,
    LangChainSummaryModel,
    LangChainTokenCounter,
)
from tests.support.builders import NO_CODE, heartbeat_log

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from langchain_core.language_models import BaseChatModel

    from contextsage import ReductionStrategy

pytestmark = pytest.mark.live


class Events(EventSink):
    def __init__(self) -> None:
        self.events: list[SummarizationEvent] = []

    @override
    async def emit(self, event: SummarizationEvent) -> None:
        self.events.append(event)


class Characters(TokenCounter):
    @override
    async def count(self, messages: Sequence[Message]) -> int:
        return sum(len(message.content) for message in messages)


@pytest.fixture
async def model() -> AsyncIterator[BaseChatModel]:
    pytest.importorskip("dotenv").load_dotenv()
    if not os.environ.get("CONTEXTSAGE_LLM_API_KEY"):
        pytest.skip("CONTEXTSAGE_LLM_API_KEY is not set")
    async with chat_model() as chat:
        yield chat


def history() -> list[BaseMessage]:
    return [
        HumanMessage("Settle order ORD-4410 for customer 123.", id="h1"),
        AIMessage("", id="a1", tool_calls=[{"id": "c1", "name": "settlement_log", "args": {}}]),
        ToolMessage(
            heartbeat_log(200)
            + "2026-10-04T09:00:00Z ERROR settlement TX-7781 failed: card declined\n",
            tool_call_id="c1",
            id="t1",
        ),
        HumanMessage("No, use customer 456 instead of customer 123.", id="h2"),
        AIMessage("Understood.", id="a2"),
        HumanMessage("What should we try next?", id="h3"),
    ]


async def test_a_real_summary_keeps_every_fact(model):
    sink = Events()
    adapter = LangChainAdapter()
    async with ContextSummarizer(
        ContextSageConfig(
            model=LangChainSummaryModel(model),
            budget=BudgetConfig(
                target=live_budget(),
                summary=live_budget(),
                target_counter=TokenizerTokenCounter(),
                summary_counter=TokenizerTokenCounter(),
            ),
            reduction=ReductionConfig(trigger=("messages", 6), keep=("messages", 1)),
            analysis=AnalysisConfig(parsing=NO_CODE),
            sink=sink,
        )
    ) as summarizer:
        result = await summarizer.summarize(
            SummarizationRequest(messages=adapter.to_messages(history()), thread_id="live")
        )
    assert result.event is not None
    text = "\n".join(message.content for message in result.messages)
    for fact in ("ORD-4410", "TX-7781", "456"):
        assert fact in text
    (event,) = sink.events
    assert event.summary_id is not None
    assert event.validation_status in {"passed", "failed_recovered"}
    assert event.output_tokens < event.input_tokens


async def test_a_real_agent_answers_from_the_compacted_context(model):
    @tool
    def settlement_log(order_id: str) -> str:
        """Return the settlement log of an order."""
        return (
            f"Settlement log for {order_id}.\n"
            + heartbeat_log(300)
            + "2026-10-04T09:00:00Z ERROR settlement TX-7781 failed: card declined\n"
        )

    sink = Events()
    middleware = IntelligentSummarizationMiddleware(
        LangChainMiddlewareConfig(
            context=ContextSageConfig(
                model=LangChainSummaryModel(model),
                budget=BudgetConfig(
                    target=live_budget(),
                    summary=live_budget(),
                    target_counter=LangChainTokenCounter(),
                    summary_counter=LangChainTokenCounter(),
                ),
                reduction=ReductionConfig(trigger=("tokens", 1_500), keep=("messages", 6)),
                analysis=AnalysisConfig(parsing=NO_CODE),
                sink=sink,
            )
        )
    )
    agent = create_agent(
        model=model,
        tools=[settlement_log],
        system_prompt="Use the settlement_log tool to investigate orders.",
        middleware=[middleware],
    )
    try:
        result = await agent.ainvoke(
            {"messages": [HumanMessage("Why did settlement of ORD-4410 fail?")]}
        )
    finally:
        await middleware.aclose()
    assert result["messages"][-1].text
    assert sink.events
    assert all(event.validation_status in {"passed", "failed_recovered"} for event in sink.events)
    assert any(event.compacted_units for event in sink.events)


@pytest.mark.parametrize(
    "strategy",
    [SequentialReduction(), HierarchicalReduction(), GroupedReduction()],
    ids=["sequential", "hierarchical", "grouped"],
)
async def test_real_model_reduces_overflow_with_each_strategy(model, strategy: ReductionStrategy):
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
    target, summary = ModelBudget(750), ModelBudget(900)
    async with ContextSummarizer(
        ContextSageConfig(
            model=LangChainSummaryModel(model),
            budget=BudgetConfig(
                target=target,
                summary=summary,
                target_counter=Characters(),
                summary_counter=Characters(),
            ),
            reduction=ReductionConfig(
                strategy=strategy,
                summary_prompt=(
                    "Summarize in one sentence of at most 18 words. "
                    "Keep PIN=007 exactly when present.\n{messages}"
                ),
                max_model_calls=24,
                max_concurrency=2,
            ),
            analysis=AnalysisConfig(parsing=NO_CODE),
        )
    ) as engine:
        result = await engine.summarize(
            SummarizationRequest(messages=messages, thread_id="live-native-overflow")
        )
    assert result.event is not None
    assert result.event.strategy == strategy.name
    assert result.event.model_calls > 0
    assert result.event.output_tokens <= target.available_tokens
    assert result.event.max_request_tokens <= summary.available_tokens
    assert any(protected in message.content for message in result.messages)
    if isinstance(strategy, SequentialReduction):
        assert result.messages[-1] is messages[-1]
