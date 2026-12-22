"""Exception hierarchy for pi2py.

Every pi2py-raised error inherits from :class:`Pi2pyError`, so callers can
catch the whole family with a single ``except Pi2pyError``. ``retryable``
distinguishes transient failures (process death, timeout, HTTP 429/5xx,
connection drops) from permanent ones (bad config, schema mismatch, 4xx
refusals).
"""

__all__ = ("Pi2pyError",)


class Pi2pyError(Exception):
    """Base class for every error raised by pi2py."""

    retryable: bool = False
