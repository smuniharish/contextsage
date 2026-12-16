from __future__ import annotations

import copy
import json
import logging
import pickle
from dataclasses import FrozenInstanceError
from types import MappingProxyType
from typing import override

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from parsefabric.compression import Tokenizer

import contextsage
from contextsage import (
    AnalysisConfig,
    BalancedPolicy,
    CompositeEventSink,
    ConfigurationError,
    EventSink,
    Fact,
    FrameworkAdapter,
    GroupedReduction,
    GroupedReductionConfig,
    HierarchicalReduction,
    JSONCompaction,
    LineageDeletion,
    LineageQuery,
    LoggingEventSink,
    MaximumCompressionPolicy,
    MaximumPreservationPolicy,
    Message,
    MessageGrouping,
    OpenTelemetryEventSink,
    PreservationPolicy,
    PreservationThresholds,
    ReductionConfig,
    SequentialReduction,
    SummarizationEvent,
    SummarizationRequest,
    SummaryLineage,
    TokenizerTokenCounter,
    TokenizerTokenCounterConfig,
    ToolCall,
)
from contextsage.sinks import deliver


def event(**overrides: object) -> SummarizationEvent:
    values: dict[str, object] = {
        "summary_id": "s1",
        "generation": 1,
        "thread_id": "t",
        "trigger_reason": "tokens>=10",
        "input_messages": 10,
        "input_tokens": 1000,
        "available_tokens": 900,
        "overflow_tokens": 100,
        "prepared_tokens": 800,
        "output_messages": 3,
        "output_tokens": 200,
        "compression_ratio": 0.2,
        "compacted_units": 2,
        "must_preserve_units": 1,
        "must_preserve_facts": 1,
        "content_kinds": {"json": 1},
        "validation_status": "passed",
        "recovery_status": "none_needed",
        "policy": "BalancedPolicy",
        "latency_ms": 1.5,
    }
    values.update(overrides)
    return SummarizationEvent(**values)  # type: ignore[arg-type]


class Recorder(EventSink):
    def __init__(self, error: Exception | None = None) -> None:
        self.events: list[SummarizationEvent] = []
        self.calls: list[str] = []
        self.error = error

    @override
    async def emit(self, event: SummarizationEvent) -> None:
        if self.error is not None:
            raise self.error
        self.events.append(event)

    @override
    async def flush(self) -> None:
        self.calls.append("flush")
        if self.error is not None:
            raise self.error

    @override
    async def close(self) -> None:
        self.calls.append("close")
        if self.error is not None:
            raise self.error


def test_version_and_public_names():
    assert contextsage.__version__
    assert all(hasattr(contextsage, name) for name in contextsage.__all__)


def test_messages_validate_role_and_content():
    with pytest.raises(ConfigurationError, match="role"):
        Message("bot", "x")  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="content"):
        Message("user", ["x"])  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="id"):
        Message("user", "x", id=[])  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="tool_calls"):
        Message("user", "x", tool_calls=(ToolCall("c", "read"),))
    with pytest.raises(ConfigurationError, match="rewritable"):
        Message("user", "x", rewritable=1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: ToolCall(1, "read"), "id and name"),  # type: ignore[arg-type]
        (lambda: ToolCall("c", "read", ["q"]), "arguments"),  # type: ignore[arg-type]
        (lambda: Fact(" ", ("x",)), "statement"),
        (lambda: SummaryLineage(1), "summary_id"),  # type: ignore[arg-type]
        (lambda: SummaryLineage("s", generation=True), "generation"),
        (lambda: SummaryLineage("s", source_summary_ids=("",)), "source_summary_ids"),
        (lambda: SummaryLineage("s", facts=["f"]), "facts"),  # type: ignore[arg-type]
        (lambda: SummaryLineage("s", protected_texts=("",)), "protected_texts"),
        (lambda: Message("user", "x", name=1), "name"),  # type: ignore[arg-type]
        (lambda: Message("assistant", "x", tool_calls=[]), "tool_calls"),  # type: ignore[arg-type]
        (lambda: Message("tool", "x", tool_call_id=1), "tool_call_id"),  # type: ignore[arg-type]
        (lambda: Message("user", "x", lineage={}), "lineage"),  # type: ignore[arg-type]
    ],
)
def test_message_models_reject_malformed_fields(build, message):
    with pytest.raises(ConfigurationError, match=message):
        build()


def test_reduction_triggers_are_frozen_copies():
    single = {"tokens": 10}
    several = [("messages", 4), {"fraction": 0.5}]
    config = ReductionConfig(trigger=single)
    multiple = ReductionConfig(trigger=several)
    single["tokens"] = 1
    several.clear()
    assert config.trigger == {"tokens": 10}
    assert isinstance(config.trigger, MappingProxyType)
    assert multiple.trigger == (("messages", 4), {"fraction": 0.5})
    assert isinstance(multiple.trigger, tuple)
    assert isinstance(multiple.trigger[1], MappingProxyType)


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: AnalysisConfig(identifier_patterns="ID-\\d+"), "identifier_patterns"),  # type: ignore[arg-type]
        (lambda: AnalysisConfig(identifier_patterns=["ID-\\d+"]), "identifier_patterns"),  # type: ignore[list-item]
        (lambda: SummarizationRequest(messages="hello"), "sequence"),  # type: ignore[arg-type]
        (
            lambda: SummarizationRequest(
                messages=[Message("user", "a", id="1"), Message("user", "b", id="1")]
            ),
            "unique",
        ),
        (lambda: LineageQuery(summary_id=" ", thread_id="t"), "summary_id"),
        (lambda: LineageQuery(summary_id="s", thread_id=" "), "thread_id"),
        (lambda: LineageQuery(summary_id="s", thread_id="t", graph_id=""), "graph_id"),
        (lambda: LineageDeletion(thread_id=""), "thread_id"),
        (lambda: LineageDeletion(thread_id=None), "thread_id"),  # type: ignore[arg-type]
    ],
)
def test_requests_and_analysis_reject_invalid_input(build, message):
    with pytest.raises(ConfigurationError, match=message):
        build()


def test_facts_reject_empty_requirements():
    with pytest.raises(ConfigurationError, match="required"):
        Fact("instruction", ("",))


def test_native_objects_are_ignored_by_equality():
    native = object()
    message = Message("user", "x", id="1", native=native)
    assert message == Message("user", "x", id="1")
    rewritten = message.with_content("y")
    assert rewritten.content == "y"
    assert rewritten.native is native
    assert not message.is_summary


def test_preservation_thresholds_are_validated():
    with pytest.raises(ConfigurationError, match="'must'"):
        PreservationThresholds(must=1.5, should=0.1, error_must=0.1)
    with pytest.raises(ConfigurationError, match="'should'"):
        PreservationThresholds(must=0.5, should=True, error_must=0.1)  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="must not exceed"):
        PreservationThresholds(must=0.4, should=0.5, error_must=0.1)


def test_builtin_policies_are_ordered():
    policies = (MaximumPreservationPolicy(), BalancedPolicy(), MaximumCompressionPolicy())
    musts = [policy.thresholds.must for policy in policies]
    assert musts == sorted(musts)
    assert [policy.json_compaction for policy in policies] == [
        JSONCompaction.MINIFY,
        JSONCompaction.COLLAPSE_RUNS,
        JSONCompaction.SAMPLE,
    ]
    assert BalancedPolicy().name == "BalancedPolicy"


def test_custom_policies_subclass_the_abc():
    class Strict(PreservationPolicy):
        @property
        @override
        def thresholds(self) -> PreservationThresholds:
            return PreservationThresholds(must=0.1, should=0.05, error_must=0.1)

        @property
        @override
        def json_compaction(self) -> JSONCompaction:
            return JSONCompaction.MINIFY

        @property
        @override
        def name(self) -> str:
            return "strict"

    assert Strict().name == "strict"
    with pytest.raises(TypeError):
        PreservationPolicy()  # type: ignore[abstract]


def test_framework_adapters_convert_whole_histories():
    class Strings(FrameworkAdapter[str]):
        @override
        def to_message(self, native: str) -> Message:
            return Message("user", native, native=native)

        @override
        def from_message(self, message: Message) -> str:
            return message.content

    adapter = Strings()
    assert adapter.propagated_errors == ()
    assert adapter.from_messages(adapter.to_messages(["a", "b"])) == ["a", "b"]


async def test_token_counter_counts_content_names_and_tool_calls():
    counter = TokenizerTokenCounter(TokenizerTokenCounterConfig(tokens_per_message=0))
    plain = await counter.count([Message("assistant", "abcd")])
    called = await counter.count(
        [Message("assistant", "abcd", name="agent", tool_calls=(ToolCall("c", "t", {"q": 1}),))]
    )
    assert plain == 1
    assert called > plain
    assert await counter.count([]) == 0
    assert counter.config.tokenizer is not None


async def test_token_counter_cache_is_bounded_and_optional():
    class Counting(Tokenizer):
        def __init__(self) -> None:
            self.calls = 0

        @override
        async def count(self, text: str) -> int:
            self.calls += 1
            return len(text)

    tokenizer = Counting()
    counter = TokenizerTokenCounter(
        TokenizerTokenCounterConfig(tokenizer=tokenizer, tokens_per_message=1, cache_size=1)
    )
    messages = [Message("user", "ab"), Message("user", "abc")]
    assert await counter.count(messages) == 7
    assert await counter.count(messages[1:]) == 4
    assert tokenizer.calls == 2
    uncached = TokenizerTokenCounter(TokenizerTokenCounterConfig(tokenizer=tokenizer, cache_size=0))
    await uncached.count(messages[:1])
    await uncached.count(messages[:1])
    assert tokenizer.calls == 4


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"tokenizer": object()}, "tokenizer"),
        ({"tokens_per_message": -1}, "tokens_per_message"),
        ({"cache_size": True}, "cache_size"),
    ],
)
def test_token_counter_rejects_invalid_arguments(arguments, message):
    with pytest.raises(ConfigurationError, match=message):
        TokenizerTokenCounterConfig(**arguments)


async def test_logging_sink_writes_one_structured_record(caplog):
    caplog.set_level(logging.INFO, logger="contextsage")
    await LoggingEventSink().emit(event())
    (record,) = caplog.records
    assert record.getMessage() == "contextsage summarization"
    assert record.contextsage["summary_id"] == "s1"  # type: ignore[attr-defined]
    with pytest.raises(ConfigurationError, match="logger"):
        LoggingEventSink("contextsage")  # type: ignore[arg-type]


async def test_opentelemetry_sink_records_every_instrument():
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    sink = OpenTelemetryEventSink(provider.get_meter("test"))
    await sink.emit(event())
    data = reader.get_metrics_data()
    assert data is not None
    names = {
        metric.name
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }
    assert names == {
        "contextsage.summarizations",
        "contextsage.input_tokens",
        "contextsage.output_tokens",
        "contextsage.compression_ratio",
        "contextsage.compacted_units",
        "contextsage.duration",
        "contextsage.model_calls",
        "contextsage.reduction_passes",
        "contextsage.source_chunks",
        "contextsage.max_request_tokens",
    }
    provider.shutdown()
    await OpenTelemetryEventSink().emit(event())


async def test_composite_sink_isolates_failing_children(caplog):
    good, bad = Recorder(), Recorder(RuntimeError("down"))
    composite = CompositeEventSink([bad, good])
    assert composite.sinks == (bad, good)
    await composite.emit(event())
    assert len(good.events) == 1
    assert "event sink Recorder failed" in caplog.text
    with pytest.raises(ExceptionGroup) as raised:
        await composite.flush()
    assert len(raised.value.exceptions) == 1
    with pytest.raises(ExceptionGroup):
        await composite.close()
    assert good.calls == ["flush", "close"]
    await CompositeEventSink([good]).close()
    with pytest.raises(ConfigurationError, match="EventSink"):
        CompositeEventSink([object()])  # type: ignore[list-item]


async def test_default_sink_hooks_do_nothing():
    class Minimal(EventSink):
        @override
        async def emit(self, event: SummarizationEvent) -> None:
            raise RuntimeError("boom")

    sink = Minimal()
    await sink.flush()
    await sink.close()
    await deliver(sink, event())


def test_events_are_content_free_dictionaries():
    record = event().as_dict()
    assert record["content_kinds"] == {"json": 1}
    assert record["policy"] == "BalancedPolicy"


def test_tool_call_arguments_are_copied_and_read_only():
    source: dict[str, object] = {"q": 1, "filters": {"tags": ["a", "b"]}}
    call = ToolCall("c", "search", source)
    source["q"] = 2
    source["filters"]["tags"].append("c")  # type: ignore[index, union-attr]
    assert call.arguments == {"q": 1, "filters": {"tags": ("a", "b")}}
    with pytest.raises(TypeError, match="immutable"):
        call.arguments["q"] = 3  # type: ignore[index]
    with pytest.raises(TypeError, match="immutable"):
        call.arguments["filters"]["extra"] = 1  # type: ignore[index]
    with pytest.raises(TypeError, match="immutable"):
        call.arguments.update(q=4)  # type: ignore[attr-defined]
    with pytest.raises(FrozenInstanceError):
        call.arguments = {}  # type: ignore[misc]
    assert json.dumps(call.arguments) == '{"q": 1, "filters": {"tags": ["a", "b"]}}'
    assert repr(call.arguments) == "{'q': 1, 'filters': {'tags': ('a', 'b')}}"


def test_tool_call_copies_are_mutable_and_values_round_trip():
    call = ToolCall("c", "search", {"filters": {"tags": ["a"]}})
    mutable = call.copy_arguments()
    mutable["filters"]["tags"].append("b")  # type: ignore[index, union-attr]
    assert mutable == {"filters": {"tags": ["a", "b"]}}
    assert type(mutable["filters"]) is dict
    assert call.arguments == {"filters": {"tags": ("a",)}}
    assert pickle.loads(pickle.dumps(call)) == call  # noqa: S301 - round-trips a local value
    assert copy.deepcopy(call) == call
    assert hash(Message("assistant", "", tool_calls=(call,))) == hash(
        Message(
            "assistant", "", tool_calls=(ToolCall("c", "search", {"filters": {"tags": ["a"]}}),)
        )
    )


def _self_referencing_list() -> list[object]:
    loop: list[object] = []
    loop.append(loop)
    return loop


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"blob": bytearray(b"x")}, r"arguments\['blob'\] must be JSON-compatible, not bytearray"),
        ({"tags": {"a"}}, "not set"),
        ({"tags": frozenset()}, "not frozenset"),
        ({"raw": b"x"}, "not bytes"),
        ({"handle": object()}, "not object"),
        ({1: "x"}, "keys must be strings"),
        ({"n": float("nan")}, "finite"),
        ({"n": float("inf")}, "finite"),
        ({"n": float("-inf")}, "finite"),
        ({"rows": [{"ok": 1}, {"bad": {"x"}}]}, r"arguments\['rows'\]\[1\]\['bad'\]"),
        ({"loop": _self_referencing_list()}, "refers to itself"),
    ],
)
def test_tool_call_rejects_non_json_arguments(arguments, message):
    with pytest.raises(ConfigurationError, match=message):
        ToolCall("c", "search", arguments)


def _nested(depth: int) -> object:
    value: object = 0
    for index in range(depth):
        wrapped: object = [value] if index % 2 else {"k": value}
        value = wrapped
    return value


def test_tool_call_bounds_argument_nesting():
    # The arguments mapping is itself the first container.
    call = ToolCall("c", "search", {"v": _nested(255)})
    assert json.loads(json.dumps(call.copy_arguments())) == {"v": _nested(255)}
    with pytest.raises(ConfigurationError, match="nests deeper than 256 containers"):
        ToolCall("c", "search", {"v": _nested(256)})
    with pytest.raises(ConfigurationError, match="nests deeper"):
        ToolCall("c", "search", {"v": _nested(100_000)})


def test_tool_call_stores_scalar_subclasses_as_plain_values():
    class Name(str):
        __slots__ = ()

    class Level(int):
        pass

    shared = {"node": "x"}
    call = ToolCall(
        "c", "search", {Name("key"): Name("value"), "level": Level(3), "a": shared, "b": shared}
    )
    assert [type(key) for key in call.arguments] == [str, str, str, str]
    assert type(call.arguments["key"]) is str
    assert type(call.arguments["level"]) is int
    assert call.arguments["a"] == call.arguments["b"] == {"node": "x"}


def test_tool_call_accepts_every_json_scalar():
    arguments = {"none": None, "yes": True, "no": False, "count": 7, "ratio": 0.5, "text": "t"}
    call = ToolCall("c", "search", {"values": [arguments]})
    assert call.arguments == {"values": (arguments,)}
    copied = call.copy_arguments()
    assert copied == {"values": [arguments]}
    assert json.loads(json.dumps(call.arguments)) == copied
    values = copied["values"]
    assert isinstance(values, list)
    row = values[0]
    assert isinstance(row, dict)
    assert type(row["yes"]) is bool
    assert type(row["ratio"]) is float


@pytest.mark.parametrize(
    "mutate",
    [
        lambda mapping: mapping.__setitem__("q", 2),
        lambda mapping: mapping.__delitem__("q"),
        lambda mapping: mapping.update(q=2),
        lambda mapping: mapping.clear(),
        lambda mapping: mapping.pop("q"),
        lambda mapping: mapping.popitem(),
        lambda mapping: mapping.setdefault("new", 1),
        lambda mapping: mapping.__ior__({"q": 2}),
        lambda mapping: mapping["nested"].__setitem__("x", 2),
    ],
    ids=["assign", "delete", "update", "clear", "pop", "popitem", "setdefault", "ior", "nested"],
)
def test_tool_call_arguments_reject_every_mutation(mutate):
    call = ToolCall("c", "search", {"q": 1, "nested": {"x": 1}})
    restored = pickle.loads(pickle.dumps(call))  # noqa: S301 - round-trips a local value
    for arguments in (call.arguments, restored.arguments, copy.deepcopy(call).arguments):
        with pytest.raises(TypeError, match="immutable"):
            mutate(arguments)
        assert arguments == {"q": 1, "nested": {"x": 1}}


def test_tool_call_arguments_cannot_be_refilled_or_rebuilt_mutably():
    call = ToolCall("c", "search", {"q": 1})
    call.arguments.__init__({"q": 2})  # type: ignore[misc]
    assert call.arguments == {"q": 1}
    merged = call.arguments | {"q": 2}  # type: ignore[operator]
    assert merged == {"q": 2}
    assert type(merged) is dict
    assert call.arguments == {"q": 1}
    assert json.loads(json.dumps(call.arguments)) == {"q": 1}


@pytest.mark.parametrize(
    ("content_kinds", "message"),
    [
        ([("json", 1)], "must be a mapping"),
        ({"": 1}, "non-empty strings"),
        ({1: 1}, "non-empty strings"),
        ({"json": True}, "non-negative integers"),
        ({"json": -1}, "non-negative integers"),
        ({"json": 1.0}, "non-negative integers"),
    ],
)
def test_event_content_kinds_are_validated(content_kinds, message):
    with pytest.raises(ConfigurationError, match=message):
        event(content_kinds=content_kinds)


def test_event_content_kinds_are_copied_and_read_only():
    kinds = {"json": 1}
    recorded = event(content_kinds=kinds)
    kinds["log"] = 2
    assert recorded.content_kinds == {"json": 1}
    with pytest.raises(TypeError, match="immutable"):
        recorded.content_kinds["log"] = 2  # type: ignore[index]
    record = recorded.as_dict()
    assert type(record["content_kinds"]) is dict
    record["content_kinds"]["log"] = 2  # type: ignore[index]
    assert recorded.content_kinds == {"json": 1}
    assert json.loads(json.dumps(recorded.as_dict()))["content_kinds"] == {"json": 1}


def test_grouped_reduction_configuration_is_immutable():
    dependencies = {"B": ["A", "A"]}
    config = GroupedReductionConfig(dependencies=dependencies, order="grouped")
    strategy = GroupedReduction(config)
    dependencies["B"].append("C")
    dependencies["C"] = ["A"]
    assert strategy.config is config
    assert dict(strategy.config.dependencies) == {"B": ("A",)}
    with pytest.raises(TypeError):
        strategy.config.dependencies["C"] = ("A",)  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        config.order = "timeline"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        strategy.config = GroupedReductionConfig()  # type: ignore[misc]
    default = GroupedReduction().config
    assert isinstance(default.grouping, MessageGrouping)
    assert isinstance(default.inner, SequentialReduction)
    assert default.order == "timeline"
    assert dict(default.dependencies) == {}
    assert isinstance(
        GroupedReduction(GroupedReductionConfig(inner=HierarchicalReduction())).config.inner,
        HierarchicalReduction,
    )
    with pytest.raises(ConfigurationError, match="GroupedReductionConfig"):
        GroupedReduction({"order": "grouped"})  # type: ignore[arg-type]


def test_token_counter_configuration_is_immutable():
    config = TokenizerTokenCounterConfig(tokens_per_message=1)
    counter = TokenizerTokenCounter(config)
    assert counter.config is config
    assert TokenizerTokenCounter().config == TokenizerTokenCounterConfig()
    with pytest.raises(FrozenInstanceError):
        config.cache_size = 0  # type: ignore[misc]
    with pytest.raises(ConfigurationError, match="TokenizerTokenCounterConfig"):
        TokenizerTokenCounter(object())  # type: ignore[arg-type]


def test_reduction_trigger_mappings_are_copied_for_every_sequence_type():
    source = {"tokens": 100}
    config = ReductionConfig(trigger=(source, ("messages", 5)))
    source["tokens"] = 1
    first = config.trigger[0]  # type: ignore[index]
    assert first == {"tokens": 100}
    assert isinstance(first, MappingProxyType)
