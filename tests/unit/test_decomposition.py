from __future__ import annotations

import json

import pytest
from parsefabric import ParseContext, ParsedEvent, ParseIssue, Parser, ParseResult
from parsefabric.builtins import TreeSitterCodeDetector
from parsefabric.capabilities import ParserCapabilities
from parsefabric.models import Evidence
from parsefabric.patterns import RegexPattern

from contextsage import Message, ParsingOptions, ReductionError
from contextsage._pipeline.decomposition import Decomposer, _classify
from contextsage._pipeline.models import Kind
from contextsage._pipeline.signals import DEFAULT_IDENTIFIER_PATTERNS
from tests.support.builders import NO_CODE, assistant, heartbeat_log, prepare, tool, units, user


def result(content: str, message_id: str = "t1") -> Message:
    return tool(content, call="call", id=message_id)


async def kinds(text: str) -> list[str]:
    return [unit.kind for unit in await units([result(text)])]


async def test_units_tile_the_message_exactly():
    text = (
        "\nIntro line.\n"
        + json.dumps({"status": "failed", "transaction_id": "TX-991"})
        + '\n\n{\n  "pretty": true\n}\n'
        + heartbeat_log(3)
        + "2024-01-01 10:00:00,123 - app - ERROR - boom\n"
        + "Traceback (most recent call last):\n"
        + '  File "app.py", line 3, in main\n'
        + "    raise ValueError('bad')\n"
        + "ValueError: bad\n"
        + "| a | b |\n|---|---|\n"
        + "Closing prose for customer 456."
    )
    decomposed = await units([result(text)])
    assert "".join(unit.text for unit in decomposed) == text
    assert [unit.kind for unit in decomposed] == [
        Kind.TEXT,
        Kind.JSON,
        Kind.JSON,
        Kind.LOG,
        Kind.LOG,
        Kind.ERROR,
        Kind.TABLE,
        Kind.TEXT,
    ]


async def test_json_units_carry_the_decoded_document():
    decomposed = await units([result('{"items": [1, 2], "ok": true}')])
    assert decomposed[0].kind == Kind.JSON
    assert decomposed[0].document is not None
    assert decomposed[0].document.value == {"items": [1, 2], "ok": True}


async def test_json_log_records_take_their_level_as_severity():
    decomposed = await units([result('{"level": "error", "msg": "boom"}')])
    assert decomposed[0].severity == "ERROR"
    assert decomposed[0].has_error


async def test_invalid_json_is_reported_and_preserved_as_unparsed(caplog):
    assert await kinds('{"unterminated": [1, 2\nnot json at all') == [Kind.UNPARSED]
    assert "preserving its message verbatim" in caplog.text


async def test_log_runs_split_by_severity_class():
    text = heartbeat_log(5) + "2024-08-01T04:00:00 WARN slow\n" + heartbeat_log(2)
    decomposed = await units([result(text)])
    assert [unit.kind for unit in decomposed] == [Kind.LOG, Kind.LOG, Kind.LOG]
    assert [unit.severity for unit in decomposed] == ["INFO", "WARNING", "INFO"]
    assert decomposed[1].first_line == 6


async def test_blank_lines_join_the_previous_unit():
    decomposed = await units([result("\n\nfirst\n\n\nINFO log line\n\n")])
    assert [unit.text for unit in decomposed] == [
        "\n\nfirst\n\n\n",
        "INFO log line\n\n",
    ]


async def test_indented_source_lines_inside_a_traceback_stay_in_it():
    text = (
        "Traceback (most recent call last):\n"
        '  File "app.py", line 3, in main\n'
        "    total = compute(order)\n"
        "ValueError: bad value\n"
    )
    decomposed = await units([result(text)])
    assert [unit.kind for unit in decomposed] == [Kind.ERROR]
    assert decomposed[0].line_severities == ("ERROR",) * 4


async def test_unindented_lines_break_a_stack_trace():
    text = "ValueError: first\nplain prose between\nKeyError: second\n"
    assert await kinds(text) == [Kind.ERROR, Kind.TEXT, Kind.ERROR]


async def test_fenced_blocks_are_one_code_unit():
    text = "Fix:\n```python\nx = 1\n\nprint(x)\n```\nDone."
    decomposed = await units([assistant(text, id="a1")])
    assert [unit.kind for unit in decomposed] == [Kind.TEXT, Kind.CODE, Kind.TEXT]
    assert decomposed[1].text == "```python\nx = 1\n\nprint(x)\n```\n"


async def test_an_unclosed_fence_runs_to_the_end():
    decomposed = await units([assistant("Start\n```\ncode line\nmore", id="a1")])
    assert decomposed[-1].kind == Kind.CODE
    assert decomposed[-1].text == "```\ncode line\nmore"


async def test_identifiers_are_extracted_in_order_without_repeats():
    text = "Order ORD-12345 for customer 456; retry ORD-12345 (request_id=abc-1)."
    (unit,) = await units([user(text, id="h1")])
    assert unit.identifiers == ("ORD-12345", "request_id=abc-1", "customer 456")


async def test_blank_messages_have_no_units():
    (unit,) = await units([user("   \n  ", id="h1"), user("hi", id="h2")])
    assert (unit.unit_id, unit.message_index) == ("message-1:0", 1)


async def test_unit_ids_fall_back_to_the_message_index():
    (unit,) = await units([user("hello")])
    assert unit.unit_id == "message-0:0"
    assert unit.message_index == 0


async def test_duplicate_message_ids_cannot_collide_during_compaction():
    messages = [user('{"a": [1, 2]}', id="same"), user('{"b": [3, 4]}', id="same")]
    prepared = await prepare(messages)
    assert [message.content for message in prepared.messages] == ['{"a":[1,2]}', '{"b":[3,4]}']
    assert len({unit.unit_id for unit in prepared.analysis.units}) == 2


class SQLParser(Parser):
    """Recognizes SELECT statements and records its name, like built-in parsers."""

    @property
    def name(self) -> str:
        return "sql"

    @property
    def version(self) -> str:
        return "1"

    @property
    def capabilities(self) -> ParserCapabilities:
        return ParserCapabilities(deterministic=True, aggregatable=True)

    async def parse(self, source: object, context: ParseContext | None = None) -> ParseResult:
        text = str(source)
        offset = context.source_offset if context and context.source_offset else 0
        event = self._with_parser_evidence(
            ParsedEvent("statement", attributes={"sql": text}),
            context,
            start_offset=offset,
            end_offset=offset + len(text.encode()),
            line_number=1,
        )
        return ParseResult(events=(event,))


class TicketParser(SQLParser):
    """A routed parser that does not record its name in the evidence."""

    @property
    def name(self) -> str:
        return "ticket"

    async def parse(self, source: object, context: ParseContext | None = None) -> ParseResult:
        text = str(source)
        offset = context.source_offset if context and context.source_offset else 0
        event = ParsedEvent(
            "ticket_reference",
            evidence=Evidence(
                start_offset=offset,
                end_offset=offset + len(text.encode()),
                line_number=1,
            ),
        )
        return ParseResult(events=(event,))


async def decomposer(options: ParsingOptions) -> Decomposer:
    return Decomposer(
        await options.build_parser(), options.build_engine(), DEFAULT_IDENTIFIER_PATTERNS
    )


async def test_routed_parsers_contribute_their_own_kind():
    sql = SQLParser()
    options = ParsingOptions(
        code_detector=None,
        routes=(
            (RegexPattern("select", r"^SELECT\b"), sql),
            (RegexPattern("ticket", r"^TICKET-\d+"), TicketParser()),
        ),
        fence_routes={"sql": sql},
    )
    text = "Query:\nSELECT id FROM orders\nTICKET-1 opened\n```sql\nSELECT 1\n```\n"
    decomposed = await (await decomposer(options)).decompose([result(text)])
    assert [unit.kind for unit in decomposed] == [
        Kind.TEXT,
        "sql",
        "ticket_reference",
        "sql",
    ]


class BrokenParser(SQLParser):
    async def parse(self, source: object, context: ParseContext | None = None) -> ParseResult:
        raise RuntimeError("parser crashed")


async def test_a_failing_parser_propagates_the_failure():
    broken = Decomposer(BrokenParser(), NO_CODE.build_engine(), DEFAULT_IDENTIFIER_PATTERNS)
    with pytest.raises(RuntimeError, match="parser crashed"):
        await broken.decompose([result("INFO a\nINFO b\n")])


class ScriptedParser(SQLParser):
    def __init__(self, parsed: ParseResult) -> None:
        self.parsed = parsed

    async def parse(self, source: object, context: ParseContext | None = None) -> ParseResult:
        return self.parsed


def scripted(parsed: ParseResult, **options: int) -> Decomposer:
    return Decomposer(
        ScriptedParser(parsed), NO_CODE.build_engine(), DEFAULT_IDENTIFIER_PATTERNS, **options
    )


async def test_reported_parse_issues_fail_instead_of_dropping_content():
    issue = ParseIssue("ValueError", "bad input")
    with pytest.raises(ReductionError, match="1 issue"):
        await scripted(ParseResult(errors=(issue,))).decompose([result("SELECT 1\n")])


async def test_messages_without_events_and_unparsed_events_are_text():
    unparsed = ParsedEvent("unparsed", evidence=Evidence(line_number=1))
    for parsed in (ParseResult(), ParseResult(events=(unparsed,))):
        (unit,) = await scripted(parsed).decompose([result("SELECT 1\n")])
        assert unit.kind == Kind.TEXT
        assert unit.text == "SELECT 1\n"


async def test_parsers_that_are_not_parallel_safe_run_sequentially(caplog):
    decomposed = await scripted(ParseResult(), max_concurrency=4).decompose(
        [result("a\n", "t1"), result("b\n", "t2")]
    )
    assert [unit.text for unit in decomposed] == ["a\n", "b\n"]
    assert "parsing sequentially" in caplog.text


def test_events_without_a_line_number_are_ignored():
    classified = _classify(["one\n", "two\n"], [ParsedEvent("note")])
    assert classified.kinds == [Kind.TEXT, Kind.TEXT]


@pytest.mark.code_detection
async def test_unfenced_code_is_detected_with_tree_sitter():
    options = ParsingOptions(code_detector=TreeSitterCodeDetector(languages=("python",)))
    await options.prepare()
    text = "Here is the fix.\ndef total(order):\n    return order.amount * 2\n"
    decomposed = await (await decomposer(options)).decompose([assistant(text, id="a1")])
    assert [unit.kind for unit in decomposed] == [Kind.TEXT, Kind.CODE]
