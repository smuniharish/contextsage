"""Errors raised by ContextSage.

`ConfigurationError` reports invalid configuration, input or unavailable resources;
`ReductionError` reports reduction failures without silently discarding data.
Provenance-store failures are reported through logging.
"""

from __future__ import annotations

__all__ = ["ConfigurationError", "ContextSageError", "ReductionError"]


class ContextSageError(Exception):
    """Base class for every error raised by ContextSage."""


class ConfigurationError(ContextSageError, ValueError):
    """Configuration, input or a required resource is invalid or unavailable.

    Raised for invalid configuration, requests and message models, and when
    parsing resources cannot be loaded during preparation.
    """


class ReductionError(ContextSageError):
    """Context reduction could not safely satisfy its configured constraints."""
