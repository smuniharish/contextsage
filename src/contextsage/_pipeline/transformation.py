"""Deterministic, signal-preserving compaction of structured content."""

from __future__ import annotations

import json
import logging
from itertools import groupby
from typing import TYPE_CHECKING

from contextsage._pipeline.models import WARNING_RANK, Kind, Preservation, severity_rank
from contextsage._pipeline.signals import mask_numbers, mask_volatile
from contextsage.contracts import JSONCompaction

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from contextsage._pipeline.models import Unit
    from contextsage.messages import Message

logger = logging.getLogger("contextsage")

LOSSLESS_KINDS = frozenset({Kind.TABLE, Kind.JSON})
"""Kinds whose compaction can be lossless, so any unit of them qualifies."""

_MIN_RUN = 3
_SAMPLE = 5
_REPEATED = "__repeated__"
_OMITTED = "__omitted__"


def plan(
    units: Sequence[Unit],
    preservation: Mapping[str, Preservation],
    messages: Sequence[Message],
) -> tuple[tuple[Unit, bool], ...]:
    """Select the units to compact and whether lossy compaction is allowed.

    Table and JSON units always qualify, because their compaction can be
    lossless: minified JSON, and counted runs of identical items and rows.
    Lossy compaction (collapsing similar log lines, and sampling JSON lists
    under `JSONCompaction.SAMPLE`) is allowed only for compressible units, so
    log units qualify only when compressible. System messages and messages
    that are not `contextsage.Message.rewritable` are never rewritten.

    Returns:
        ``(unit, lossy)`` pairs in history order.
    """
    selected: list[tuple[Unit, bool]] = []
    for unit in units:
        if unit.role == "system" or not messages[unit.message_index].rewritable:
            continue
        lossy = preservation[unit.unit_id] is Preservation.COMPRESSIBLE
        if unit.kind in LOSSLESS_KINDS or (unit.kind == Kind.LOG and lossy):
            selected.append((unit, lossy))
    return tuple(selected)


def _log_keys(unit: Unit, lines: Sequence[str]) -> list[str | None]:
    """Similarity keys of log lines; ``None`` for lines that never collapse.

    Masking runs once over the whole unit rather than line by line.
    """
    stable = mask_volatile(unit.text)
    with_numbers = stable.splitlines()
    without_numbers = mask_numbers(stable).splitlines()
    keys: list[str | None] = []
    for index, (line, severity) in enumerate(zip(lines, unit.line_severities, strict=True)):
        if index in unit.identifier_lines or not line.strip():
            keys.append(None)
            continue
        masked = with_numbers if severity_rank(severity) >= WARNING_RANK else without_numbers
        keys.append(" ".join(masked[index].split()))
    return keys


def _terminator(line: str) -> str:
    return line[len(line.rstrip("\r\n")) :] or "\n"


def collapse_repeats(unit: Unit) -> str:
    """Collapse runs of similar consecutive lines, keeping each run's ends.

    Log lines are similar when they differ only in timestamps, hexadecimal IDs
    and (below warning level) numbers; table rows only when identical. Lines
    with an identifier and blank lines are never collapsed. A run of three or
    more similar lines keeps its first and last line and replaces the rest
    with a marker naming the omitted line range.

    Returns:
        The compacted text.
    """
    lines = unit.text.splitlines(keepends=True)
    keys = (
        [line.strip() or None for line in lines]
        if unit.kind == Kind.TABLE
        else _log_keys(unit, lines)
    )
    output: list[str] = []
    for key, group in groupby(range(len(lines)), key=keys.__getitem__):
        indexes = list(group)
        omitted = indexes[1:-1]
        first, last = indexes[0], indexes[-1]
        marker = (
            f"... {len(omitted)} similar lines omitted "
            f"(lines {unit.first_line + first + 1}-{unit.first_line + last - 1}) ..."
            f"{_terminator(lines[first])}"
        )
        if (
            key is None
            or len(indexes) < _MIN_RUN
            or sum(len(lines[index]) for index in omitted) <= len(marker)
        ):
            output.extend(lines[index] for index in indexes)
        else:
            output.extend((lines[first], marker, lines[last]))
    return "".join(output)


class _Number(str):
    """A JSON number kept as its original literal, so no precision is lost."""

    __slots__ = ()


class _Object(tuple[tuple[str, object], ...]):
    """A JSON object kept as ordered pairs, so duplicate keys survive."""

    __slots__ = ()


def _reject_constant(name: str) -> object:
    raise ValueError(f"non-standard JSON constant {name}")


def load_exact(text: str) -> object:
    """Parse JSON text without altering numbers, key order or duplicate keys.

    Raises:
        ValueError: If the text is not standard JSON.
    """
    return json.loads(
        text,
        parse_float=_Number,
        parse_int=_Number,
        parse_constant=_reject_constant,
        object_pairs_hook=_Object,
    )


def _dumps(value: object) -> str:
    if isinstance(value, _Number):
        return str(value)
    if isinstance(value, _Object):
        return "{" + ",".join(f"{_dumps(key)}:{_dumps(item)}" for key, item in value) + "}"
    if isinstance(value, dict):
        return "{" + ",".join(f"{_dumps(key)}:{_dumps(item)}" for key, item in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ",".join(_dumps(item) for item in value) + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _compact_list(items: list[object], *, sample: bool) -> list[object]:
    """Collapse identical adjacent items and sample long lists, only where shorter.

    Only consecutive runs collapse, so item order is always preserved.
    """
    keys = [_dumps(item) for item in items]
    groups = [
        [index for index, _ in run] for _, run in groupby(enumerate(keys), key=lambda pair: pair[1])
    ]
    markers: dict[int, object] = {}
    skipped: set[int] = set()
    for indexes in groups:
        count = len(indexes)
        if count == 1:
            continue
        item = items[indexes[0]]
        marker = {_REPEATED: count, "value": item}
        if len(_dumps(marker)) < len(_dumps(item)) * count + count - 1:
            markers[indexes[0]] = marker
            skipped.update(indexes[1:])
    output = [markers.get(index, item) for index, item in enumerate(items) if index not in skipped]
    if sample and len(output) > 2 * _SAMPLE:
        middle = output[_SAMPLE:-_SAMPLE]
        marker = {_OMITTED: len(middle)}
        middle_length = sum(len(_dumps(item)) for item in middle) + len(middle) - 1
        if len(_dumps(marker)) < middle_length:
            output = [*output[:_SAMPLE], marker, *output[-_SAMPLE:]]
    return output


def _compact_value(value: object, *, sample: bool) -> object:
    if isinstance(value, _Object):
        return _Object((key, _compact_value(item, sample=sample)) for key, item in value)
    if isinstance(value, dict):
        return {key: _compact_value(item, sample=sample) for key, item in value.items()}
    if isinstance(value, list):
        return _compact_list([_compact_value(item, sample=sample) for item in value], sample=sample)
    return value


def compact_json(value: object, mode: JSONCompaction) -> str:
    """Re-serialize a JSON document compactly; see `JSONCompaction`.

    A run is collapsed, and a list sampled, only when the result is shorter.
    Values from `load_exact` keep their original number literals and keys.

    Returns:
        The compact JSON text.
    """
    if mode is not JSONCompaction.MINIFY:
        value = _compact_value(value, sample=mode is JSONCompaction.SAMPLE)
    return _dumps(value)


def compact(unit: Unit, *, mode: JSONCompaction, lossy: bool) -> str | None:
    """Return the compacted text of ``unit``, or ``None`` to keep it unchanged.

    Without ``lossy``, `JSONCompaction.SAMPLE` compacts JSON like
    `JSONCompaction.COLLAPSE_RUNS`, which loses nothing. Compaction that fails
    or does not make the text shorter is discarded, so the original content is
    never at risk. JSON is re-read from the unit's own text so number literals,
    key order and duplicate keys stay exact; text that is not standard JSON,
    such as ``NaN``, is kept unchanged.
    """
    try:
        if unit.kind == Kind.JSON:
            if unit.document is None:
                return None
            try:
                document = load_exact(unit.text)
            except ValueError:
                return None
            effective = (
                JSONCompaction.COLLAPSE_RUNS
                if mode is JSONCompaction.SAMPLE and not lossy
                else mode
            )
            core = compact_json(document, effective)
            leading = unit.text[: len(unit.text) - len(unit.text.lstrip())]
            new_text = leading + core + unit.text[len(unit.text.rstrip()) :]
        else:
            new_text = collapse_repeats(unit)
    except Exception:
        logger.warning(
            "contextsage could not compact a %s unit; it is kept unchanged",
            unit.kind,
            exc_info=True,
        )
        return None
    return new_text if len(new_text) < len(unit.text) else None
