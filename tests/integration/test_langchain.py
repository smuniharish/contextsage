from __future__ import annotations

import asyncio
import itertools
import threading
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, override

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    AnyMessage,
    ChatMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphBubbleUp
from parsefabric import ChatMessage as PromptMessage
from parsefabric.execution import AsyncExecutionBackend

from contextsage import (
    AnalysisConfig,
    BudgetConfig,
    ConfigurationError,
    ContextSageConfig,
    ContextSageError,
    EventSink,
    LineageDeletion,
    LineageQuery,
    Message,
    ModelBudget,
    ParsingOptions,
    ProtectedSpan,
    ReductionConfig,
    ReductionError,
    SummaryLineage,
    ToolCall,
)
from contextsage.integrations.langchain import (
    GROUP_KEY,
    PROTECTED_SPANS_KEY,
    IntelligentSummarizationMiddleware,
    LangChainAdapter,
    LangChainMiddlewareConfig,
    LangChainSummaryModel,
    LangChainTokenCounter,
)

SUMMARY = "SUMMARY-TEXT the user said hello several times."
ADAPTER = LangChainAdapter()


def fake(text: str = SUMMARY, **fields: Any) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=itertools.repeat(AIMessage(content=text)), **fields)


class Failing(GenericFakeChatModel):
    error: Any = None

    @override
    async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
        raise self.error


def middleware(
    model: Any = None, *, sink: EventSink | None = None
) -> IntelligentSummarizationMiddleware:
    counter = LangChainTokenCounter()
    return IntelligentSummarizationMiddleware(
        LangChainMiddlewareConfig(
            context=ContextSageConfig(
                model=LangChainSummaryModel(model if model is not None else fake()),
                budget=BudgetConfig(
                    target=ModelBudget(128_000),
                    summary=ModelBudget(128_000),
                    target_counter=counter,
                    summary_counter=counter,
                ),
                reduction=ReductionConfig(trigger=("messages", 4), keep=("messages", 2)),
                analysis=AnalysisConfig(
                    parsing=ParsingOptions(code_detector=None, backend=AsyncExecutionBackend())
                ),
                sink=sink,
            )
        )
    )


def history(count: int) -> list[AnyMessage]:
    return [HumanMessage(content=f"hello number {index}", id=f"m{index}") for index in range(count)]


def runtime(thread_id: str | None = "t1") -> Any:
    return SimpleNamespace(
        execution_info=SimpleNamespace(thread_id=thread_id),
        server_info=SimpleNamespace(graph_id="graph"),
    )


def test_adapter_converts_every_role():
    natives = [
        SystemMessage(content="rules", id="s"),
        HumanMessage(content="hi", id="h", name="ann"),
        AIMessage(
            content="",
            id="a",
            tool_calls=[{"id": "c1", "name": "search", "args": {"q": 1}, "type": "tool_call"}],
        ),
        ToolMessage(content="found", id="t", tool_call_id="c1"),
        ChatMessage(content="dev", role="developer", id="d"),
        ChatMessage(content="odd", role="narrator", id="n"),
    ]
    messages = ADAPTER.to_messages(natives)
    assert [message.role for message in messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "system",
        "user",
    ]
    assert messages[1].name == "ann"
    assert messages[2].tool_calls[0].arguments == {"q": 1}
    assert messages[3].tool_call_id == "c1"
    assert ADAPTER.from_messages(messages) == natives
    assert all(
        rebuilt is native
        for rebuilt, native in zip(ADAPTER.from_messages(messages), natives, strict=True)
    )


def test_adapter_creates_native_messages_for_new_messages():
    created = ADAPTER.from_messages(
        [
            Message("system", "rules", id="s"),
            Message("user", "hi", id="h"),
            Message("assistant", "ok", tool_calls=(ToolCall("c1", "search", {"q": 1}),)),
            Message("tool", "r", tool_call_id="c1"),
        ]
    )
    assert [type(message) for message in created] == [
        SystemMessage,
        HumanMessage,
        AIMessage,
        ToolMessage,
    ]
    assert created[3].tool_call_id == "c1"  # type: ignore[attr-defined]


def test_adapter_round_trips_nested_tool_arguments_independently():
    args = {"filters": {"tags": ["a", "b"]}, "limit": 2}
    native = AIMessage(
        content="", id="a", tool_calls=[{"id": "c1", "name": "search", "args": args}]
    )
    (message,) = ADAPTER.to_messages([native])
    native.tool_calls[0]["args"]["filters"]["tags"].append("mutated")
    assert message.tool_calls[0].arguments == {"filters": {"tags": ("a", "b")}, "limit": 2}
    (created,) = ADAPTER.from_messages([replace(message, native=None)])
    created_args = created.tool_calls[0]["args"]  # type: ignore[attr-defined]
    assert created_args == {"filters": {"tags": ["a", "b"]}, "limit": 2}
    assert type(created_args["filters"]["tags"]) is list
    created_args["filters"]["tags"].append("c")
    assert message.tool_calls[0].arguments["filters"] == {"tags": ("a", "b")}


def test_adapter_rewrites_content_and_marks_summaries():
    native = HumanMessage(content="old", id="h", additional_kwargs={"keep": True})
    rewritten = ADAPTER.from_message(ADAPTER.to_message(native).with_content("new"))
    assert rewritten.content == "new"
    assert rewritten.additional_kwargs == {"keep": True}
    lineage = SummaryLineage(summary_id="h", generation=2)
    stamped = Message("user", "summary", id="h", lineage=lineage, native=native)
    summary = ADAPTER.from_message(stamped)
    assert summary.additional_kwargs["lc_source"] == "summarization"
    assert summary.additional_kwargs["keep"] is True
    restored = ADAPTER.to_message(summary)
    assert restored.lineage == lineage
    fresh = ADAPTER.from_message(Message("user", "summary", id="h", lineage=lineage))
    assert isinstance(fresh, HumanMessage)
    assert ADAPTER.to_message(fresh).lineage == lineage


def test_adapter_rejects_damaged_summary_lineage():
    native = HumanMessage(
        content="summary",
        id="s",
        additional_kwargs={"contextsage": {"summary_id": "s", "facts": "invalid"}},
    )
    with pytest.raises(ConfigurationError, match="lineage"):
        ADAPTER.to_message(native)


def test_external_summary_without_contextsage_lineage_is_not_marked_as_ours():
    native = HumanMessage(
        content="Here is a summary",
        id="external-summary",
        additional_kwargs={"lc_source": "summarization"},
    )
    message = ADAPTER.to_message(native)
    assert message.lineage is None


def test_non_text_content_is_never_rewritten():
    native = HumanMessage(
        content=[{"type": "text", "text": "see"}, {"type": "image", "url": "https://x/y.png"}]
    )
    message = ADAPTER.to_message(native)
    assert message.content == "see"
    assert not message.rewritable


def test_adapter_propagates_langgraph_control_flow():
    assert ADAPTER.propagated_errors == (GraphBubbleUp,)


async def test_summary_model_wraps_a_chat_model():
    chat = fake("done")
    model = LangChainSummaryModel(chat)
    assert model.model is chat
    assert model.name == "langchain:GenericFakeChatModel"
    assert await model.complete([PromptMessage("user", "summarize")]) == "done"


def test_summary_model_reads_the_context_window_from_the_profile():
    assert LangChainSummaryModel(fake(profile={"max_input_tokens": 1000})).max_input_tokens == 1000
    assert LangChainSummaryModel(fake(profile={"max_input_tokens": 0})).max_input_tokens is None
    assert LangChainSummaryModel(fake()).max_input_tokens is None


def test_summary_model_accepts_model_identifiers(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    assert LangChainSummaryModel("openai:gpt-5-mini").name == "langchain:ChatOpenAI"
    with pytest.raises(ConfigurationError, match="cannot initialize model"):
        LangChainSummaryModel("no-such-provider:model")
    with pytest.raises(ConfigurationError, match="BaseChatModel"):
        LangChainSummaryModel(object())  # type: ignore[arg-type]


async def test_token_counter_uses_the_counting_function():
    counter = LangChainTokenCounter(len)
    assert await counter.count([Message("user", "a"), Message("user", "b")]) == 2
    assert await LangChainTokenCounter().count([Message("user", "hello " * 40)]) > 10
    with pytest.raises(ConfigurationError, match="callable"):
        LangChainTokenCounter(42)  # type: ignore[arg-type]


async def test_middleware_configuration():
    counter = LangChainTokenCounter()
    context = ContextSageConfig(
        model=LangChainSummaryModel(fake()),
        budget=BudgetConfig(
            target=ModelBudget(128_000),
            summary=ModelBudget(128_000),
            target_counter=counter,
            summary_counter=counter,
        ),
    )
    with pytest.raises(ConfigurationError, match="LangChainAdapter"):
        LangChainMiddlewareConfig(context=context, adapter=object())  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="ContextSageConfig"):
        LangChainMiddlewareConfig(context=object())  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="LangChainMiddlewareConfig"):
        IntelligentSummarizationMiddleware(context)  # type: ignore[arg-type]
    configured = middleware(fake(profile={"max_input_tokens": 50_000}))
    assert configured.summarizer._budget.maximum_context_tokens == 128_000
    assert configured.summarizer._summary_budget == ModelBudget(128_000)
    await configured.aclose()


async def test_before_model_replaces_the_history():
    hook = middleware()
    assert await hook.abefore_model({"messages": history(3)}, runtime()) is None
    update = await hook.abefore_model({"messages": history(5)}, runtime())
    assert update is not None
    removal, summary, *kept = update["messages"]
    assert removal.id == "__remove_all__"
    assert summary.additional_kwargs["lc_source"] == "summarization"
    assert [message.id for message in kept] == ["m3", "m4"]
    links = await hook.alineage(LineageQuery(summary_id=summary.id, thread_id="t1"))
    assert {"m0", "m1", "m2"} <= {link.source_id for link in links}
    assert await hook.adelete_lineage(LineageDeletion(thread_id="t1")) == len(links)
    await hook.aclose()


def test_synchronous_hook_runs_on_a_private_loop():
    hook = middleware()
    update = hook.before_model({"messages": history(5)}, runtime(None))
    assert update is not None
    assert hook.before_model({"messages": history(2)}, runtime(None)) is None
    asyncio.run(hook.aclose())
    asyncio.run(hook.aclose())
    with pytest.raises(ContextSageError, match="closed"):
        hook.before_model({"messages": history(2)}, runtime(None))


async def test_cancelled_close_finishes_cleanup_before_stopping_the_private_loop():
    started = threading.Event()
    release = threading.Event()

    class BlockingSink(EventSink):
        @override
        async def emit(self, event: Any) -> None:
            pass

        @override
        async def flush(self) -> None:
            started.set()
            await asyncio.to_thread(release.wait)

    hook = middleware(sink=BlockingSink())
    await asyncio.to_thread(hook.before_model, {"messages": history(2)}, runtime(None))
    thread = hook._loop._thread
    assert thread is not None
    closing = asyncio.create_task(hook.aclose())
    try:
        assert await asyncio.to_thread(started.wait, 5)
        closing.cancel()
        await asyncio.sleep(0)
        assert not closing.done()
        closing.cancel()
        await asyncio.sleep(0)
        assert not closing.done()
        concurrent_close = asyncio.create_task(hook.aclose())
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(closing, timeout=5)
        await asyncio.wait_for(concurrent_close, timeout=5)
        assert not thread.is_alive()
    finally:
        release.set()
        if not closing.done():
            with pytest.raises(asyncio.CancelledError):
                await closing
        await hook.aclose()


async def test_close_propagates_cancellation_raised_by_cleanup(monkeypatch):
    hook = middleware()
    close_resources = hook._close_resources

    async def cancelled_cleanup() -> None:
        await close_resources()
        raise asyncio.CancelledError

    monkeypatch.setattr(hook, "_close_resources", cancelled_cleanup)
    with pytest.raises(asyncio.CancelledError):
        await hook.aclose()


async def test_graph_control_flow_is_never_swallowed():
    hook = middleware(Failing(messages=iter(()), error=GraphBubbleUp()))
    with pytest.raises(GraphBubbleUp):
        await hook.abefore_model({"messages": history(5)}, runtime())
    failed = middleware(Failing(messages=iter(()), error=RuntimeError("down")))
    with pytest.raises(ReductionError, match="summary model failed"):
        await failed.abefore_model({"messages": history(5)}, runtime())
    await hook.aclose()
    await failed.aclose()


def agent(hook: IntelligentSummarizationMiddleware) -> Any:
    return create_agent(
        model=GenericFakeChatModel(messages=itertools.repeat(AIMessage(content="final answer"))),
        middleware=[hook],
        checkpointer=InMemorySaver(),
    )


async def test_agent_history_is_summarized_and_checkpointed():
    hook = middleware()
    graph = agent(hook)
    config = {"configurable": {"thread_id": "agent-thread"}}
    result = await graph.ainvoke({"messages": history(5)}, config)
    summary, *rest = result["messages"]
    assert summary.additional_kwargs["lc_source"] == "summarization"
    assert [message.id for message in rest[:2]] == ["m3", "m4"]
    assert rest[-1].content == "final answer"
    links = await hook.alineage(LineageQuery(summary_id=summary.id, thread_id="agent-thread"))
    assert {"m0", "m1", "m2"} <= {link.source_id for link in links}
    state = await graph.aget_state(config)
    assert state.values["messages"][0].id == summary.id
    await hook.aclose()


async def test_summary_model_calls_are_hidden_from_streams():
    hook = middleware()
    graph = agent(hook)
    generated = "".join(
        [
            str(chunk.content)
            async for chunk, _ in graph.astream(
                {"messages": history(5)},
                {"configurable": {"thread_id": "streamed"}},
                stream_mode="messages",
            )
            if isinstance(chunk, AIMessageChunk)
        ]
    )
    assert "final answer" in generated
    assert SUMMARY not in generated
    await hook.aclose()


def test_synchronous_agents_are_supported():
    hook = middleware()
    result = agent(hook).invoke({"messages": history(5)}, {"configurable": {"thread_id": "sync"}})
    assert result["messages"][0].additional_kwargs["lc_source"] == "summarization"
    asyncio.run(hook.aclose())


def test_group_and_exact_span_metadata_round_trip():
    original = HumanMessage(
        content="Exact VALUE and other text",
        additional_kwargs={
            GROUP_KEY: "task-a",
            PROTECTED_SPANS_KEY: [{"start": 0, "end": 11}],
        },
    )
    message = ADAPTER.to_message(original)
    assert message.group_id == "task-a"
    assert message.protected_spans == (ProtectedSpan(0, 11),)
    assert ADAPTER.from_message(message) is original
    fresh = Message(
        "user", message.content, group_id=message.group_id, protected_spans=message.protected_spans
    )
    assert ADAPTER.to_message(ADAPTER.from_message(fresh)) == fresh


@pytest.mark.parametrize(
    "metadata",
    [
        {GROUP_KEY: ""},
        {GROUP_KEY: 1},
        {PROTECTED_SPANS_KEY: "not spans"},
        {PROTECTED_SPANS_KEY: [1]},
        {PROTECTED_SPANS_KEY: [{"start": "0", "end": 2}]},
        {PROTECTED_SPANS_KEY: [{"start": True, "end": 2}]},
        {PROTECTED_SPANS_KEY: [{"start": 0, "end": None}]},
        {PROTECTED_SPANS_KEY: [{"start": -1, "end": 2}]},
        {PROTECTED_SPANS_KEY: [{"start": 0, "end": 100}]},
    ],
)
def test_invalid_group_and_protection_metadata_is_reported(metadata):
    with pytest.raises(ConfigurationError):
        ADAPTER.to_message(HumanMessage(content="short", additional_kwargs=metadata))
