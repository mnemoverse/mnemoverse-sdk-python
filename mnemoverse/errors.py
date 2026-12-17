"""Mnemoverse SDK error types."""

from __future__ import annotations

from datetime import datetime


class MnemoError(Exception):
    """Base error for all Mnemoverse API errors."""

    def __init__(
        self,
        message: str,
        status: int | None = None,
        retryable: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        # ``None`` means the server did not send an instruction, so callers
        # retain the SDK's status-based compatibility behaviour.
        self.retryable = retryable


class MnemoAuthError(MnemoError):
    """Invalid or missing API key (401), or a key without access (403).

    ``status`` is the code the server sent. Constructed directly, it is 401.
    """

    def __init__(self, message: str = "Invalid or missing API key") -> None:
        super().__init__(message, status=401, retryable=False)


class MnemoRateLimitError(MnemoError):
    """A limit was hit (429). Three refusals share the status:

    - The per-minute rate limit. ``retryable`` is ``True`` (``None`` from an
      older server) and ``retry_after`` is a short wait in seconds.
    - The daily limit. :attr:`is_daily_limit` is ``True`` and ``reset_at``
      says when it comes back. ``retry_after`` is the time to that moment,
      which can be hours: do not sleep on it.
    - The stored-memory limit, or a plan state that blocks writes.
      ``retryable`` is ``False`` and :attr:`is_daily_limit` is ``False``:
      waiting does not lift it, and the message says what does.

    ``reset_at`` is a timezone-aware UTC ``datetime``; ``daily_limit`` and
    ``daily_used`` are the day's allowance and how much of it is spent. All
    three are ``None`` unless the server reported the daily limit.
    """

    def __init__(
        self,
        message: str = "Rate limit exceeded",
        retry_after: float | None = None,
        retryable: bool | None = None,
        *,
        reset_at: datetime | None = None,
        daily_limit: int | None = None,
        daily_used: int | None = None,
    ) -> None:
        super().__init__(message, status=429, retryable=retryable)
        self.retry_after = retry_after
        self.reset_at = reset_at
        self.daily_limit = daily_limit
        self.daily_used = daily_used

    @property
    def is_daily_limit(self) -> bool:
        """Whether this is the daily limit, which resets at 00:00 UTC.

        ``retryable is False`` does not answer that: the stored-memory limit
        is not retryable either. Only the daily refusal carries a reset time
        and the day's numbers.
        """
        return (
            self.reset_at is not None
            or self.daily_limit is not None
            or self.daily_used is not None
        )


class MnemoUnavailableError(MnemoError):
    """Service unreachable — circuit breaker open, network error, or timeout."""

    def __init__(self, message: str, cause: Exception | None = None) -> None:
        super().__init__(message, status=None)
        self.__cause__ = cause
