"""The built-in token counter."""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from parsefabric.compression import DEFAULT_TOKENIZER, Tokenizer

from contextsage.contracts import TokenCounter
from contextsage.errors import ConfigurationError, ReductionError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from contextsage.messages import Message

__all__ = ["TokenizerTokenCounter", "TokenizerTokenCounterConfig"]


def _positive(value: object, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigurationError(f"{name} must be an integer >= {minimum}")
    return value


def _token_count(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ReductionError("a token counter must return a non-negative integer")
    return value


class _CheckedTokenCounter(TokenCounter):
    def __init__(self, counter: TokenCounter) -> None:
        self._counter = counter

    @override
    async def count(self, messages: Sequence[Message]) -> int:
        return _token_count(await self._counter.count(messages))


@dataclass(frozen=True, slots=True, kw_only=True)
class TokenizerTokenCounterConfig:
    """Configuration of a `TokenizerTokenCounter`.

    Attributes:
        tokenizer: Counts the tokens of a text. Defaults to parsefabric's
            approximate tokenizer (one token per four UTF-8 bytes); pass the
            model's own tokenizer for exact budgets.
        tokens_per_message: Overhead added for every message.
        cache_size: Most messages whose counts are cached; 0 disables the
            cache.

    Raises:
        ConfigurationError: If a field is invalid.
    """

    tokenizer: Tokenizer = DEFAULT_TOKENIZER
    tokens_per_message: int = 3
    cache_size: int = 4096

    def __post_init__(self) -> None:
        if not isinstance(self.tokenizer, Tokenizer):
            raise ConfigurationError("tokenizer must be a parsefabric Tokenizer")
        _positive(self.tokens_per_message, "tokens_per_message", minimum=0)
        _positive(self.cache_size, "cache_size", minimum=0)


class TokenizerTokenCounter(TokenCounter):
    """Counts messages with a parsefabric `parsefabric.compression.Tokenizer`.

    Each message costs the tokens of its content, author name and tool calls,
    plus a fixed per-message overhead for the chat format. Counts are cached
    per message, so re-counting a growing history only tokenizes new
    messages.

    Args:
        config: Tokenizer, per-message overhead and cache size. Defaults to
            `TokenizerTokenCounterConfig()`.

    Raises:
        ConfigurationError: If ``config`` is not a `TokenizerTokenCounterConfig`.
    """

    def __init__(self, config: TokenizerTokenCounterConfig | None = None) -> None:
        if config is None:
            config = TokenizerTokenCounterConfig()
        if not isinstance(config, TokenizerTokenCounterConfig):
            raise ConfigurationError("config must be a contextsage.TokenizerTokenCounterConfig")
        self._config = config
        self._cache: OrderedDict[str, int] = OrderedDict()

    @property
    def config(self) -> TokenizerTokenCounterConfig:
        """The immutable configuration this counter was created with."""
        return self._config

    @staticmethod
    def _text(message: Message) -> str:
        parts = [message.content]
        if message.name:
            parts.append(message.name)
        parts.extend(
            f"{call.name} {json.dumps(call.arguments, ensure_ascii=False, default=str)}"
            for call in message.tool_calls
        )
        return "\n".join(parts)

    async def _count_one(self, message: Message) -> int:
        text = self._text(message)
        tokenizer = self._config.tokenizer
        overhead = self._config.tokens_per_message
        limit = self._config.cache_size
        if limit == 0:
            return _token_count(await tokenizer.count(text)) + overhead
        cached = self._cache.get(text)
        if cached is not None:
            self._cache.move_to_end(text)
            return cached
        tokens = _token_count(await tokenizer.count(text)) + overhead
        self._cache[text] = tokens
        if len(self._cache) > limit:
            self._cache.popitem(last=False)
        return tokens

    @override
    async def count(self, messages: Sequence[Message]) -> int:
        total = 0
        for message in messages:
            total += await self._count_one(message)
        return total
