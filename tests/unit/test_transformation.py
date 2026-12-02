from __future__ import annotations

import json
import re

import pytest

import contextsage._pipeline.pipeline as pipeline_module
from contextsage import (
    BalancedPolicy,
    Fact,
    JSONCompaction,
    MaximumCompressionPolicy,
    MaximumPreservationPolicy,
    Message,
    SummaryLineage,
)
from contextsage._pipeline import transformation
from contextsage._pipeline.models import Kind, ParsedJSON, Preservation, Unit
from contextsage._pipeline.pipeline import _retain_facts
from contextsage._pipeline.signals import (
    DEFAULT_IDENTIFIER_PATTERNS,
    find_identifiers,
)
from contextsage._pipeline.transformation import (
    collapse_repeats,
    compact,
    compact_json,
    plan,
)
from contextsage._pipeline.validation import validate
from tests.support.builders import heartbeat_log, pipeline, system, tool, units, user


def log_unit(
    text: str,
    severities: tuple[str | None, ...] | None = None,
    kind: str = Kind.LOG,
    patterns: tuple[re.Pattern[str], ...] = DEFAULT_IDENTIFIER_PATTERNS,
) -> Unit:
    lines = text.splitlines(keepends=True)
    identifiers, identifier_lines = find_identifiers(text, patterns)
    return Unit(
        unit_id="u",
        message_index=0,
        role="tool",
        kind=kind,
        text=text,
        first_line=10,
        line_severities=severities or tuple("INFO" for _ in lines),
        identifiers=identifiers,
        identifier_lines=identifier_lines,
    )


def test_collapse_keeps_run_ends_and_reports_the_omitted_range():
    text = heartbeat_log(50)
    compacted = collapse_repeats(log_unit(text))
    lines = compacted.splitlines(keepends=True)
    original = text.splitlines(keepends=True)
    assert lines == [
        original[0],
        "... 48 similar lines omitted (lines 11-58) ...\n",
        original[-1],
    ]


def test_short_runs_and_identifier_lines_are_kept():
    text = "INFO ok\nINFO ok\n" + "".join(
        f"INFO request_id=req-{index} done\n" for index in range(5)
    )
    assert collapse_repeats(log_unit(text)) == text


def test_runs_shorter_than_the_marker_are_kept():
    text = "a 1\na 2\na 3\n"
    assert collapse_repeats(log_unit(text)) == text


def test_warnings_keep_distinct_numbers():
    text = "".join(f"WARN slow query took {index}00 ms on shard 7\n" for index in range(1, 6))
    severities = tuple("WARNING" for _ in range(5))
    assert collapse_repeats(log_unit(text, severities)) == text


def test_table_rows_collapse_only_when_identical():
    rows = "| sku | qty |\n|---|---|\n" + "| A-1 | 1 |\n" * 6 + "| B-2 | 3 |\n" * 2
    compacted = collapse_repeats(log_unit(rows, kind=Kind.TABLE))
    assert compacted == (
        "| sku | qty |\n|---|---|\n| A-1 | 1 |\n"
        "... 4 similar lines omitted (lines 13-16) ...\n"
        "| A-1 | 1 |\n| B-2 | 3 |\n| B-2 | 3 |\n"
    )


def test_marker_reuses_the_line_terminator():
    text = "".join(f"2024-01-01T00:00:{index:02d} INFO tick\r\n" for index in range(6))
    compacted = collapse_repeats(log_unit(text))
    assert "omitted (lines 11-14) ...\r\n" in compacted


def test_marker_terminator_defaults_to_newline():
    text = "".join(f"2024-01-01T00:00:{index:02d} INFO tick\n" for index in range(5))
    text = text.rstrip("\n")
    compacted = collapse_repeats(log_unit(text))
    assert compacted.endswith("INFO tick")


DOCUMENT = {
    "items": [{"sku": "A-1"}] * 3 + [{"sku": "B-2"}] + [{"sku": "A-1"}] * 2,
    "tags": ["x", "y"],
}


def expand(value: object) -> object:
    """Undo balanced compaction: repeat every collapsed run."""
    if isinstance(value, dict):
        return {key: expand(item) for key, item in value.items()}
    if isinstance(value, list):
        expanded: list[object] = []
        for item in value:
            if isinstance(item, dict) and "__repeated__" in item:
                expanded.extend([expand(item["value"])] * item["__repeated__"])
            else:
                expanded.append(expand(item))
        return expanded
    return value


def test_maximum_preservation_only_minifies():
    assert compact_json(DOCUMENT, JSONCompaction.MINIFY) == json.dumps(
        DOCUMENT, separators=(",", ":")
    )


def test_balanced_collapses_adjacent_duplicates_losslessly():
    compacted = json.loads(compact_json(DOCUMENT, JSONCompaction.COLLAPSE_RUNS))
    assert compacted["items"] == [
        {"__repeated__": 3, "value": {"sku": "A-1"}},
        {"sku": "B-2"},
        {"sku": "A-1"},
        {"sku": "A-1"},
    ]
    assert expand(compacted) == DOCUMENT


def test_collapsing_never_lengthens_the_document():
    assert compact_json([0, 0, 1, 1, 1], JSONCompaction.COLLAPSE_RUNS) == "[0,0,1,1,1]"
    assert compact_json([0, 1, 0], JSONCompaction.SAMPLE) == "[0,1,0]"
    assert compact_json(list(range(11)), JSONCompaction.SAMPLE) == json.dumps(
        list(range(11)), separators=(",", ":")
    )


def test_maximum_compression_samples_without_reordering():
    compacted = json.loads(compact_json(DOCUMENT, JSONCompaction.SAMPLE))
    assert expand(compacted) == DOCUMENT
    first, second = {"s": "retrying primary"}, {"s": "connected replica"}
    alternating = [first, second] * 3 + [first]
    assert json.loads(compact_json(alternating, JSONCompaction.SAMPLE)) == alternating
    long_list = list(range(30))
    sampled = json.loads(compact_json(long_list, JSONCompaction.SAMPLE))
    assert sampled == [0, 1, 2, 3, 4, {"__omitted__": 20}, 25, 26, 27, 28, 29]


def test_json_compaction_keeps_number_literals_and_duplicate_keys():
    text = (
        '{\n  "amount": 0.10000000000000000555,\n  "big": 1234567890123456789012.5,'
        '\n  "n": 1.10,\n  "k": 1,\n  "k": 2\n}'
    )
    unit = Unit(
        unit_id="u",
        message_index=0,
        role="tool",
        kind=Kind.JSON,
        text=text,
        first_line=1,
        line_severities=(),
        identifiers=(),
        document=ParsedJSON({"amount": 0.1}),
    )
    assert compact(unit, mode=JSONCompaction.MINIFY, lossy=True) == (
        '{"amount":0.10000000000000000555,"big":1234567890123456789012.5,"n":1.10,"k":1,"k":2}'
    )


def test_non_standard_json_is_kept_unchanged():
    for text in ('{"value":   NaN}', 'Result: {"rows": [1, 1, 1, 1, 1, 1, 1, 1]}'):
        unit = Unit(
            unit_id="u",
            message_index=0,
            role="tool",
            kind=Kind.JSON,
            text=text,
            first_line=1,
            line_severities=(),
            identifiers=(),
            document=ParsedJSON({"rows": [1] * 8}),
        )
        assert compact(unit, mode=JSONCompaction.COLLAPSE_RUNS, lossy=True) is None


def test_non_ascii_text_is_kept_readable():
    assert compact_json({"name": "Zoë"}, JSONCompaction.COLLAPSE_RUNS) == '{"name":"Zoë"}'


def test_compact_json_unit_keeps_surrounding_whitespace():
    document = {"items": [1] * 20}
    text = "\n" + json.dumps(document, indent=2) + "\n\n"
    unit = Unit(
        unit_id="u",
        message_index=0,
        role="tool",
        kind=Kind.JSON,
        text=text,
        first_line=1,
        line_severities=(),
        identifiers=(),
        document=ParsedJSON(document),
    )
    compacted = compact(unit, mode=JSONCompaction.COLLAPSE_RUNS, lossy=True)
    assert compacted == '\n{"items":[{"__repeated__":20,"value":1}]}\n\n'


def test_compact_json_without_a_document_is_skipped():
    unit = log_unit("{}", kind=Kind.JSON)
    assert compact(unit, mode=JSONCompaction.COLLAPSE_RUNS, lossy=True) is None


def test_compaction_that_does_not_shrink_is_discarded():
    assert compact(log_unit("INFO a\n"), mode=JSONCompaction.COLLAPSE_RUNS, lossy=True) is None


def test_compaction_failures_keep_the_unit(monkeypatch, caplog):
    def broken(*args: object, **kwargs: object) -> str:
        raise RuntimeError("bug")

    monkeypatch.setattr(transformation, "collapse_repeats", broken)
    unit = log_unit(heartbeat_log(20))
    assert compact(unit, mode=JSONCompaction.COLLAPSE_RUNS, lossy=True) is None
    assert "could not compact a log unit" in caplog.text


async def test_plan_selects_structured_units_in_text_messages():
    messages = [
        system("INFO a\nINFO b\nINFO c\n", id="s"),
        tool(heartbeat_log(5), call="c", id="t"),
        Message("user", heartbeat_log(5), id="h", rewritable=False),
        tool("plain prose", call="d", id="p"),
        tool('{"a": [1, 1, 1]}', call="e", id="j"),
    ]
    decomposed = await units(messages)
    levels = {unit.unit_id: Preservation.COMPRESSIBLE for unit in decomposed}
    assert [(unit.unit_id, lossy) for unit, lossy in plan(decomposed, levels, messages)] == [
        ("message-1:0", True),
        ("message-4:0", True),
    ]
    levels = {unit.unit_id: Preservation.MUST for unit in decomposed}
    assert [(unit.unit_id, lossy) for unit, lossy in plan(decomposed, levels, messages)] == [
        ("message-4:0", False),
    ]


def test_must_preserve_json_is_only_compacted_losslessly():
    items = [{"sku": "A-1", "qty": 1}] * 30
    unit = Unit(
        unit_id="u",
        message_index=0,
        role="tool",
        kind=Kind.JSON,
        text=json.dumps(items),
        first_line=1,
        line_severities=(None,),
        identifiers=(),
        document=ParsedJSON(items),
    )
    lossless = compact(unit, mode=JSONCompaction.SAMPLE, lossy=False)
    assert lossless is not None
    assert expand(json.loads(lossless)) == items
    lossy = compact(unit, mode=JSONCompaction.SAMPLE, lossy=True)
    assert lossy == '[{"__repeated__":30,"value":{"sku":"A-1","qty":1}}]'


@pytest.mark.parametrize(
    "policy", [MaximumPreservationPolicy(), BalancedPolicy(), MaximumCompressionPolicy()]
)
async def test_compaction_keeps_literal_facts_without_discarding_safe_work(policy):
    messages = [user('{"items": [ 1, 2 ]}'), user('{"MUST": null}')]
    prepared = await (await pipeline(policy)).prepare(messages)
    assert prepared.analysis.facts
    assert validate(prepared.messages, prepared.analysis.facts).missing == ()
    assert prepared.messages[0].content == '{"items":[1,2]}'
    assert prepared.messages[1] is messages[1]
    assert prepared.compacted_units == 1


async def test_compaction_does_not_restore_facts_absent_from_the_original_history():
    fact = Fact("Missing earlier fact", ("missing earlier fact",))
    message = Message(
        "user",
        '{"items": [ 1, 2 ]}',
        lineage=SummaryLineage(summary_id="s", facts=(fact,)),
    )
    prepared = await (await pipeline()).prepare([message])
    assert prepared.messages[0].content == '{"items":[1,2]}'
    assert validate(prepared.messages, prepared.analysis.facts).missing == (fact,)
    assert prepared.compacted_units == 1


def text_unit(unit_id: str, index: int, text: str) -> Unit:
    return Unit(unit_id, index, "user", Kind.TEXT, text, 1, (), ())


def test_fact_guard_keeps_safe_compaction_in_the_same_message():
    first, second = '{"MUST": null}\n', '{"items": [ 1, 2 ]}'
    message = user(first + second)
    units = (text_unit("a", 0, first), text_unit("b", 0, second))
    fact = Fact("User instruction", ('{"MUST": null}',))
    compacted, count = _retain_facts(
        [message], units, {"a": '{"MUST":null}\n', "b": '{"items":[1,2]}'}, (fact,)
    )
    assert compacted[0].content == first + '{"items":[1,2]}'
    assert count == 1


def test_fact_guard_rechecks_all_original_facts_after_each_restore():
    messages = [user("A0 and filler"), user("Z and more filler"), user('{"x": [1, 2]}')]
    units = tuple(
        text_unit(str(index), index, message.content) for index, message in enumerate(messages)
    )
    facts = (Fact("A0", ("A0",)), Fact("Z", ("Z",)))
    compacted, count = _retain_facts(
        messages, units, {"0": "x", "1": "A0", "2": '{"x":[1,2]}'}, facts
    )
    assert validate(compacted, facts).missing == ()
    assert compacted[0] is messages[0]
    assert compacted[1] is messages[1]
    assert compacted[2].content == '{"x":[1,2]}'
    assert count == 1


def test_fact_guard_batches_long_cascades(monkeypatch):
    count = 150
    messages = [user(f"fact{index:04d} padded") for index in range(count)]
    units = tuple(
        text_unit(str(index), index, message.content) for index, message in enumerate(messages)
    )
    facts = tuple(Fact(f"fact{index:04d}", (f"fact{index:04d}",)) for index in range(count))
    replacements = {
        str(index): "x" if index == 0 else f"fact{index - 1:04d}" for index in range(count)
    }
    original_validate = pipeline_module.validate
    calls = 0

    def counted_validate(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_validate(*args, **kwargs)

    monkeypatch.setattr(pipeline_module, "validate", counted_validate)
    compacted, rewrites = _retain_facts(messages, units, replacements, facts)
    assert compacted == messages
    assert rewrites == 0
    assert calls <= 4


def test_fact_guard_restores_a_message_when_a_fact_spans_units():
    messages = [user("alpha beta"), user('{"x": [1, 2]}')]
    units = (
        text_unit("a", 0, "alpha "),
        text_unit("b", 0, "beta"),
        text_unit("c", 1, messages[1].content),
    )
    fact = Fact("alpha beta", ("alpha beta",))
    compacted, count = _retain_facts(messages, units, {"a": "alpha", "c": '{"x":[1,2]}'}, (fact,))
    assert compacted[0] is messages[0]
    assert compacted[1].content == '{"x":[1,2]}'
    assert count == 1


def test_fact_guard_keeps_the_history_when_a_loss_cannot_be_attributed(monkeypatch, caplog):
    messages = [user("ticket ORD-7"), user('{"x": [1, 2]}')]
    units = (text_unit("a", 0, messages[0].content), text_unit("b", 1, messages[1].content))

    def lossy_rebuild(history, units, replacements):
        return [user("ticket"), user('{"x":[1,2]}')]

    monkeypatch.setattr(pipeline_module, "rebuild", lossy_rebuild)
    compacted, count = _retain_facts(
        messages, units, {"b": '{"x":[1,2]}'}, (Fact("ORD-7", ("ORD-7",)),)
    )
    assert compacted == messages
    assert count == 0
    assert "skipped compaction to preserve required facts" in caplog.text


def test_fact_guard_preserves_each_part_of_a_fact_spanning_messages():
    messages = [user("foo"), user("bar")]
    units = (text_unit("a", 0, "foo"), text_unit("b", 1, "bar"))
    fact = Fact("joined", ("foo", "bar"))
    compacted, count = _retain_facts(messages, units, {"a": "f"}, (fact,))
    assert compacted == messages
    assert count == 0


@pytest.mark.parametrize("pattern", [re.compile(r"worker-\d")])
def test_custom_identifier_patterns_protect_lines(pattern):
    text = heartbeat_log(10)
    assert collapse_repeats(log_unit(text, patterns=(pattern,))) == text
