"""Errors raised by ContextSage.

`ConfigurationError` reports invalid configuration or unavailable resources;
`ReductionError` reports reduction failures without silently discarding data.
Provenance-store failures are reported through logging.
"""

from __future__ import annotations

__all__ = ["ConfigurationError", "ContextSageError", "ReductionError"]


class ContextSageError(Exception):
    """Base class for every error raised by ContextSage."""


class ConfigurationError(ContextSageError, ValueError):
    """The middleware configuration is invalid or its resources are unavailable.

    Raised by `contextsage.ContextSummarizer` or an integration for invalid
    arguments, and when parsing resources cannot be loaded during preparation.
    """


class ReductionError(ContextSageError):
    """Context reduction could not safely satisfy its configured constraints."""
