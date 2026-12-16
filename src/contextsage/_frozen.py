"""Read-only JSON containers for frozen public value objects."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Never, override

from contextsage.errors import ConfigurationError

__all__ = ["FrozenDict", "JSONValue", "freeze_json", "thaw_json"]

type JSONValue = (
    bool | int | float | str | tuple[JSONValue, ...] | FrozenDict[str, JSONValue] | None
)
"""A JSON value whose arrays are tuples and whose objects are `FrozenDict`."""


class FrozenDict[K, V](dict[K, V]):
    """A ``dict`` whose contents are fixed when it is created.

    Subclassing ``dict`` keeps the value a real mapping that ``json``,
    ``print`` and ``dict(...)`` treat exactly like a plain dictionary. The
    contents are set in ``__new__``, so calling ``__init__`` again cannot
    refill it, and every mutating method raises ``TypeError``.
    """

    __slots__ = ()

    def __new__(cls, *args: object, **kwargs: object) -> FrozenDict[K, V]:
        self = super().__new__(cls)
        dict.__init__(self, *args, **kwargs)  # pyrefly: ignore[no-matching-overload]
        return self

    @override
    def __init__(self, *_args: object, **_kwargs: object) -> None:
        """Contents are set once, in ``__new__``."""

    def _immutable(self, *_args: object, **_kwargs: object) -> Never:
        raise TypeError(f"{type(self).__name__} is immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    __ior__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable

    @override
    def __hash__(self) -> int:
        return hash(frozenset(self.items()))

    @override
    def __reduce__(self) -> tuple[type[FrozenDict[K, V]], tuple[dict[K, V]]]:
        return type(self), (dict(self),)

    @override
    def __repr__(self) -> str:
        return dict.__repr__(self)


# Subclasses of these types are copied as the plain type, so a custom
# subclass instance (which may carry mutable attributes) is never stored.
_PLAIN_SCALARS: tuple[type[str], type[int]] = (str, int)

# Well below the interpreter recursion limit, so deep input fails cleanly.
_MAX_DEPTH = 256


def freeze_json(value: object, *, path: str) -> JSONValue:
    """Return a read-only deep copy of a JSON value, validating every node.

    Accepts ``None``, strings, booleans, integers, finite floats, mappings
    with string keys, and lists or tuples of those values, nested at most
    256 containers deep. Subclasses of the scalar types are
    copied as the plain type.

    Raises:
        ConfigurationError: If any value is not JSON-compatible, a mapping key
            is not a string, a float is not finite, a container refers to
            itself, or containers nest deeper than 256.
    """
    return _freeze(value, path, set())


def _freeze(value: object, path: str, active: set[int]) -> JSONValue:
    if value is None or isinstance(value, bool):
        return value
    for plain in _PLAIN_SCALARS:
        if isinstance(value, plain):
            return plain(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigurationError(f"{path} must be a finite number, not {value!r}")
        return float(value)
    if not isinstance(value, (Mapping, list, tuple)):
        raise ConfigurationError(f"{path} must be JSON-compatible, not {type(value).__name__}")
    if id(value) in active:
        raise ConfigurationError(f"{path} refers to itself")
    if len(active) >= _MAX_DEPTH:
        raise ConfigurationError(f"{path} nests deeper than {_MAX_DEPTH} containers")
    active.add(id(value))
    try:
        if isinstance(value, Mapping):
            items: dict[str, JSONValue] = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise ConfigurationError(f"{path} keys must be strings, not {key!r}")
                items[str.__str__(key)] = _freeze(item, f"{path}[{key!r}]", active)
            return FrozenDict(items)
        return tuple(_freeze(item, f"{path}[{index}]", active) for index, item in enumerate(value))
    finally:
        active.discard(id(value))


def thaw_json(value: JSONValue) -> object:
    """Return a mutable deep copy of a value made by `freeze_json`."""
    if isinstance(value, Mapping):
        return {key: thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw_json(item) for item in value]
    return value
