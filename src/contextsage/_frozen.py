"""Read-only JSON-compatible containers for frozen public value objects."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Never, override

__all__ = ["FrozenDict", "freeze", "thaw"]


class FrozenDict[K, V](dict[K, V]):
    """A ``dict`` that cannot be changed after construction.

    Subclassing ``dict`` keeps the value a real mapping that ``json``,
    ``print`` and ``dict(...)`` treat exactly like a plain dictionary.
    """

    __slots__ = ()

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


def freeze(value: object) -> object:
    """Return ``value`` with every nested mapping and list made read-only."""
    if isinstance(value, Mapping):
        return FrozenDict({key: freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    return value


def thaw(value: object) -> object:
    """Return a mutable deep copy of a value made by `freeze`."""
    if isinstance(value, Mapping):
        return {key: thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw(item) for item in value]
    return value
