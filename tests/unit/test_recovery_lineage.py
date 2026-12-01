from __future__ import annotations

from dataclasses import replace

import pytest

from contextsage import Fact, Message, ProtectedSpan, ReductionError, SummaryLineage
from contextsage._pipeline.lineage import (
    carried_facts,
    new_summary_id,
    stamp,
    summary_message,
)
from contextsage._pipeline.recovery import (
    FACTS_HEADING,
    facts_block,
    restate,
)
from tests.support.builders import system, user

FACTS = (Fact("TX-991", ("TX-991",)), Fact("User correction: use 456", ("456",)))


def summary(text: str, summary_id: str = "s1", **lineage) -> Message:
    return stamp(
        summary_message(text),
        summary_id=summary_id,
        generation=lineage.get("generation", 1),
        source_summary_ids=lineage.get("source_summary_ids", ()),
        facts=lineage.get("facts", ()),
    )


def test_facts_block():
    assert facts_block(FACTS) == f"{FACTS_HEADING}\n- TX-991\n- User correction: use 456"


def test_facts_block_states_each_fact_once():
    identifier = Fact("customer 456", ("customer 456",))
    correction = Fact('User correction: "use customer 456 instead"', ("456",))
    longer, shorter = Fact("ORD-12", ("ORD-12",)), Fact("ORD-1", ("ORD-1",))
    assert facts_block((identifier, correction, longer, shorter)) == (
        f'{FACTS_HEADING}\n- User correction: "use customer 456 instead"\n- ORD-12\n- ORD-1'
    )


def test_restate_appends_to_the_summary_message():
    messages = [summary("Here is a summary.", facts=FACTS), user("next", id="h")]
    restated = restate(messages, FACTS[:1])
    assert restated[0].content == f"Here is a summary.\n\n{FACTS_HEADING}\n- TX-991"
    assert restated[0].id == "s1"
    assert restated[0].lineage == messages[0].lineage
    assert restated[1] is messages[1]


def test_restating_again_extends_the_existing_facts_section():
    messages = [summary("Here is a summary.", facts=FACTS), user("next", id="h")]
    once = restate(messages, FACTS[:1])
    once[0] = once[0].with_content(f"{once[0].content}\nExact required text:\n- keep")
    twice = restate(once, FACTS[1:])
    assert twice[0].content == (
        f"Here is a summary.\n\n{FACTS_HEADING}\n- TX-991\n- User correction: use 456"
        "\nExact required text:\n- keep"
    )


def test_restating_never_moves_a_protected_span_after_the_facts_section():
    content = f"Summary.\n\n{FACTS_HEADING}\n- TX-991\nkeep"
    span_start = content.index("keep")
    protected = replace(
        summary(content), protected_spans=(ProtectedSpan(span_start, span_start + 4),)
    )
    restated = restate([protected], FACTS[1:])
    assert restated[0].content == f"{content}\n\n{FACTS_HEADING}\n- User correction: use 456"


def test_restate_inserts_a_summary_after_system_messages():
    messages = [system("rules", id="s"), user("next", id="h")]
    restated = restate(messages, FACTS[:1])
    assert [message.role for message in restated] == ["system", "user", "user"]
    assert restated[1].is_summary


def test_restate_never_rewrites_a_summary_that_is_not_rewritable():
    frozen = Message("user", "s", id="s1", rewritable=False, lineage=SummaryLineage("s1"))
    restated = restate([frozen], FACTS[:1])
    assert restated[1] is frozen
    assert restated[0].is_summary


def test_summary_identity_and_lineage():
    summary_id = new_summary_id()
    assert summary_id.startswith("contextsage-summary-")
    assert new_summary_id() != summary_id
    stamped = summary("summary", summary_id, generation=3, source_summary_ids=("old",), facts=FACTS)
    assert stamped.id == summary_id
    assert stamped.role == "user"
    assert stamped.lineage == SummaryLineage(summary_id, 3, ("old",), FACTS)
    assert stamped.lineage is not None
    assert stamped.lineage.to_dict() == {
        "summary_id": summary_id,
        "generation": 3,
        "source_summary_ids": ["old"],
        "facts": [
            {"statement": "TX-991", "required": ["TX-991"]},
            {"statement": "User correction: use 456", "required": ["456"]},
        ],
        "protected_texts": [],
    }
    assert carried_facts([user("x", id="h"), stamped]) == FACTS


def test_lineage_round_trips_through_a_dictionary():
    lineage = SummaryLineage("s1", 2, ("s0",), FACTS)
    assert SummaryLineage.from_dict(lineage.to_dict(), summary_id="s1") == lineage


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("summary_id", ""),
        ("summary_id", "other"),
        ("generation", True),
        ("generation", 0),
        ("source_summary_ids", ["a", 1]),
        ("source_summary_ids", "a"),
        ("facts", "invalid"),
        ("facts", ["not a mapping"]),
        ("facts", [{"statement": 7, "required": ["x"]}]),
        ("facts", [{"statement": "x", "required": "x"}]),
        ("facts", [{"statement": "x", "required": []}]),
        ("facts", [{"statement": "x", "required": ["x", " "]}]),
        ("protected_texts", [1]),
    ],
)
def test_malformed_lineage_records_fail_without_dropping_data(field, value):
    record = SummaryLineage("s9").to_dict()
    record[field] = value
    with pytest.raises(ValueError, match=field if field != "facts" else "fact"):
        SummaryLineage.from_dict(record, summary_id="s9")
    with pytest.raises(ValueError, match="mapping"):
        SummaryLineage.from_dict(1, summary_id="s9")


def test_carried_facts_reject_facts_their_statement_does_not_satisfy():
    broken = summary("s", facts=(Fact("ORD-12", ("ORD-1",)), FACTS[0]))
    with pytest.raises(ReductionError, match="lineage"):
        carried_facts([broken])


def test_exact_protections_round_trip_and_are_not_silently_discarded():
    lineage = SummaryLineage("s1", protected_texts=("Exact CASE\nand whitespace",))
    assert SummaryLineage.from_dict(lineage.to_dict(), summary_id="s1") == lineage
    record = lineage.to_dict()
    record["protected_texts"] = [1]
    with pytest.raises(ValueError, match="protected_texts"):
        SummaryLineage.from_dict(record, summary_id="s1")
