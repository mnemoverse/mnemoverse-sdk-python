"""Async Mnemoverse client using httpx."""

from __future__ import annotations

import os
import re
from datetime import date, datetime, timezone
from typing import Any, Literal
from uuid import UUID

import httpx

from mnemoverse._retry import CircuitBreaker, retry_with_backoff
from mnemoverse.errors import (
    MnemoAuthError,
    MnemoError,
    MnemoRateLimitError,
    MnemoUnavailableError,
)
from mnemoverse.types import (
    FeedbackResponse,
    GraphResponse,
    HealthResponse,
    HistoryResponse,
    ReadResponse,
    RecentResponse,
    StatsResponse,
    WriteBatchResponse,
    WriteResponse,
)

_DEFAULT_BASE_URL = "https://core.mnemoverse.com"
_API_KEY_ENV_VAR = "MNEMOVERSE_API_KEY"


def _resolve_api_key(api_key: str | None) -> str:
    """Resolve the API key: explicit argument wins, then the environment.

    An empty string is treated the same as ``None`` — a caller that
    interpolates a missing config value into an empty string should not
    silently pass "no api_key" checks.
    """
    if api_key:
        return api_key
    env_key = os.environ.get(_API_KEY_ENV_VAR)
    if env_key:
        return env_key
    raise ValueError(
        "No API key: pass api_key= or set the "
        f"{_API_KEY_ENV_VAR} environment variable"
    )


def _isoformat(value: datetime | str) -> str:
    """Accept either a datetime or an already-formatted string.

    Callers reach for both: a datetime when they computed the boundary, a string
    when they are echoing a watermark the server gave them. Rejecting the string
    form would make round-tripping a cursor-adjacent value needlessly awkward.
    """
    return value.isoformat() if isinstance(value, datetime) else value


# An event date has to open with a full calendar date. The service reads a bare
# number as Unix seconds, so "2026" and "20261104" would be accepted and stored
# as moments in 1970, and a stored event date cannot be changed.
_FULL_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _event_date(value: datetime | date | str, field: str = "occurred_at") -> str:
    """An ``occurred_at`` as the service takes it: ISO 8601 text.

    A time without an offset is sent without one. The service reads it as UTC,
    which the docstrings say; this function does not decide it for the caller.
    Whether the date is plausible is left to the service, which has the clock.
    """
    if isinstance(value, date):  # every datetime is a date
        return value.isoformat()
    if isinstance(value, str) and _FULL_DATE.match(value):
        return value
    raise ValueError(
        f"{field} must be a datetime, a date, or an ISO 8601 string that starts with "
        f"a full date, such as 2026-11-04 or 2026-11-04T15:30:00+03:00; got {value!r}. "
        "If only the month or the year is known, leave it out and put the date in the content."
    )


def _batch_item(index: int, item: dict[str, Any]) -> dict[str, Any]:
    """One item of a batch as it is sent: as given, with its event date as text.

    A new dict when there is a date, because the item belongs to the caller.
    """
    occurred_at = item.get("occurred_at")
    if occurred_at is None:
        return item
    return {**item, "occurred_at": _event_date(occurred_at, f"items.{index}.occurred_at")}


def _counts_towards_breaker(exc: Exception) -> bool:
    """Whether an error is evidence that the service may be unhealthy.

    Retry policy and health policy are deliberately separate. Caller errors do
    not count; a permanent 5xx still does even when Core says retrying it would
    be futile. A non-retryable 429 is a permanent caller/quota rejection, while
    older retryable/unspecified 429 responses retain the historical behaviour.
    Transport-shaped errors have no status and continue to count.
    """
    if isinstance(exc, MnemoError) and exc.status is not None:
        if 400 <= exc.status < 500:
            return exc.status == 429 and exc.retryable is not False
        return exc.status >= 500
    return True


# FastAPI prefixes each error location with where it was found; keeping it would
# turn "content" into "body.content" for no gain to the reader.
_LOC_SOURCES = ("body", "query", "path", "header", "cookie")


def _error_field(loc: Any) -> str:
    """Name the offending field from a validation error's ``loc`` path."""
    if not isinstance(loc, list) or not loc:
        return ""
    parts = [str(part) for part in loc]
    if len(parts) > 1 and parts[0] in _LOC_SOURCES:
        parts = parts[1:]
    return ".".join(parts)


def _format_validation_errors(data: Any, summary: str) -> str:
    """Extract actionable validation details not already present in summary."""
    details = data.get("details") if isinstance(data, dict) else None
    errors = details.get("errors") if isinstance(details, dict) else None
    if not isinstance(errors, list):
        return ""

    parts: list[str] = []
    for error in errors:
        if not isinstance(error, dict):
            continue
        message = str(error.get("msg") or "").strip()
        if not message:
            continue
        field = _error_field(error.get("loc"))
        rendered = f"{field}: {message}" if field else message
        # Core versions that enrich their top-level message may already carry
        # this exact detail (possibly with the source prefix, e.g. ``body.``).
        if rendered not in summary:
            parts.append(rendered)
    return "; ".join(parts)


# Where the daily refusal sends the caller when its body does not name a page
# (core's own ``details.upgrade_url`` is used when it is there).
_UPGRADE_URL = "https://console.mnemoverse.com/dashboard/usage"


def _wire_int(value: Any) -> int | None:
    """An integer from a JSON body, or None. A JSON ``true`` is not a count."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _parse_reset_at(body_value: Any, header_value: str | None) -> datetime | None:
    """When the daily limit resets, as a timezone-aware UTC datetime.

    Core says it twice on a daily-limit 429 and nowhere else:
    ``details.reset_at`` (ISO 8601) and the ``X-DailyLimit-Reset`` header (Unix
    seconds). The body is read first, the header when the body value is absent
    or cannot be read. ``None`` when neither gives a time: building an error
    must never fail on a value it cannot parse.
    """
    if isinstance(body_value, str):
        text = body_value.strip()
        # ``fromisoformat`` accepts a ``Z`` suffix only from Python 3.11.
        if text[-1:] in ("Z", "z"):
            text = f"{text[:-1]}+00:00"
        try:
            parsed = datetime.fromisoformat(text)
            if parsed.tzinfo is None:
                # The quota day is a UTC day, so a time with no offset is UTC.
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)
        except (ValueError, OverflowError):
            pass
    if header_value:
        try:
            return datetime.fromtimestamp(int(header_value), tz=timezone.utc)
        except (ValueError, OverflowError, OSError):
            pass
    return None


def _daily_limit_message(error: MnemoRateLimitError, upgrade_url: Any) -> str:
    """Say the daily refusal in words: used up, when it comes back, how to go on now.

    Core's own text ("Daily limit reached (N/M). Upgrade at ...") does not say
    when the limit resets, and that is the one thing a caller needs to decide
    not to wait. The only way forward named is the upgrade.
    """
    used_up = "Daily limit used up"
    if error.daily_limit is not None and error.daily_used is not None:
        used_up = f"{used_up} ({error.daily_used}/{error.daily_limit})"
    resets = "It resets at 00:00 UTC"
    if error.reset_at is not None:
        resets = f"It resets at {error.reset_at:%H:%M} UTC on {error.reset_at:%Y-%m-%d}"
    if not (isinstance(upgrade_url, str) and upgrade_url.startswith("https://")):
        upgrade_url = _UPGRADE_URL
    return f"{used_up}. {resets}. Upgrade to continue now: {upgrade_url}"


class AsyncMnemoClient:
    """Async client for the Mnemoverse Memory API.

    Features:
    - Circuit breaker (5 failures → open → 30s half-open)
    - Timeout (10s default)
    - Retry with exponential backoff (3 attempts, rate-limit-aware)
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = _DEFAULT_BASE_URL,
        timeout: float = 10.0,
        max_retries: int = 3,
    ) -> None:
        """Create a client.

        ``api_key`` is optional: when it is ``None`` or empty, the key is
        read from the ``MNEMOVERSE_API_KEY`` environment variable. An
        explicit ``api_key`` always wins over the environment. Raises
        ``ValueError`` when neither is set.
        """
        self._api_key = _resolve_api_key(api_key)
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._max_retries = max_retries
        self._cb = CircuitBreaker(failure_threshold=5, reset_timeout=30.0)
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                headers={
                    "X-Api-Key": self._api_key,
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                timeout=self._timeout,
            )
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    def _forget_client(self) -> None:
        """Drop the pooled HTTP client without closing it.

        A last resort for the sync wrapper: when the event loop the pool is
        bound to is going away and the pool could not be closed on it, keeping
        the reference would hand the next call a connection tied to a dead
        loop, which is exactly how 0.2.0 failed. Letting go of it costs at most
        one idle socket, which the OS reclaims; keeping it costs every later
        call.
        """
        self._client = None

    async def __aenter__(self) -> AsyncMnemoClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    # --- Public API ---

    async def write(
        self,
        content: str,
        *,
        concepts: list[str] | None = None,
        domain: str = "general",
        metadata: dict[str, Any] | None = None,
        external_ref: str | None = None,
        supersedes: list[UUID | str] | None = None,
        fingerprint: str | None = None,
        occurred_at: datetime | date | str | None = None,
    ) -> WriteResponse:
        """Store a single memory atom.

        A write can be refused without an error, so check ``stored`` on the
        response. When the exact text is already saved in the same domain,
        ``duplicate_of`` is the id of the memory that has it. Nothing sent with
        a refused write is applied: no concepts, no event date, no
        ``supersedes``.

        ``occurred_at`` is when the remembered thing happened, when that is not
        the moment of this write: a ``datetime``, a ``date``, or an ISO 8601
        string that starts with a full date. The service reads a time without a
        UTC offset as UTC, and a date alone as 00:00 UTC of that day. So pass an
        aware ``datetime`` for a local time; ``datetime.now()`` is naive. Reads
        filter and order by this date instead of the time the memory was saved,
        and it cannot be changed later. Leave it out when only the month or the
        year is known, for a fact that is still true, and for a plan, and put
        the date in ``content``. The service refuses a date before 1970 or more
        than 5 minutes in the future with a :class:`MnemoError` (``status`` 400)
        and stores nothing. A string that does not start with a full date is a
        ``ValueError``, raised before any request.

        ``supersedes`` marks this write as the correction for one or more
        earlier atoms (own-organization ids, at most 32): the new atom is
        stored and every listed one is marked superseded by it, in a single
        transaction — all of it or none. Rejected by the server (422) on
        :meth:`write_batch`, and alongside an ``xroom:`` domain.
        ``fingerprint`` (at most 512 characters, a task hash for example) lets a
        later :meth:`read` with the same fingerprint find this atom by exact
        match instead of by similarity.
        """
        body: dict[str, Any] = {"content": content, "domain": domain}
        if concepts:
            body["concepts"] = concepts
        if metadata:
            body["metadata"] = metadata
        if external_ref:
            body["external_ref"] = external_ref
        if supersedes:
            body["supersedes"] = [str(sid) for sid in supersedes]
        if fingerprint is not None:
            body["fingerprint"] = fingerprint
        if occurred_at is not None:
            body["occurred_at"] = _event_date(occurred_at)
        data = await self._request("POST", "/api/v1/memory/write", json=body)
        return WriteResponse.model_validate(data)

    async def write_batch(
        self,
        items: list[dict[str, Any]],
    ) -> WriteBatchResponse:
        """Store up to 500 atoms in one request.

        An item is a dict with the arguments of :meth:`write` under the same
        names. ``content`` is required; ``supersedes`` and the address of a
        shared room are not accepted here. ``occurred_at`` takes the same
        values as in :meth:`write`. One date that is refused, here or by the
        service, fails the whole request and nothing is stored; the error names
        the item, as in ``items.3.occurred_at``.

        Each result has ``stored``. A refused item has ``reason`` and, for an
        exact duplicate, ``duplicate_of``; an item that failed has ``error``.
        """
        body = {"items": [_batch_item(index, item) for index, item in enumerate(items)]}
        data = await self._request("POST", "/api/v1/memory/write-batch", json=body)
        return WriteBatchResponse.model_validate(data)

    async def read(
        self,
        query: str,
        *,
        top_k: int = 10,
        domain: str | None = None,
        min_relevance: float = 0.3,
        include_associations: bool = True,
        concepts: list[str] | None = None,
        since: datetime | str | None = None,
        until: datetime | str | None = None,
        order_by: str | None = None,
        exclude_author: str | None = None,
        include_history: bool = False,
        fingerprint: str | None = None,
        diversity: float = 0.0,
        concept: str | None = None,
    ) -> ReadResponse:
        """Query memory with semantic search + Hebbian expansion.

        ``include_history=True`` asks for superseded revisions alongside live
        ones: each carries ``superseded_by``, and any item that replaced
        something carries ``supersedes``. History competes under the same
        ranking and ``top_k`` as everything else, so a read may return part of
        a chain; :meth:`history` follows the chain itself.
        ``fingerprint`` asks for an exact episodic match on a fingerprint given
        at write time (``episodic_hit`` on the response says whether it hit).

        ``diversity`` (0 to 1, default 0) keeps near-copies from taking several
        slots: above 0, a match too similar to one already picked gives its
        slot to the next distinct memory (maximal marginal relevance). It
        changes which memories come back, not their scores, and applies only
        when there are more matches than ``top_k`` and ``top_k`` is below 200.

        ``concept`` returns only memories that carry this concept, matched
        exactly, case included: pass it as an item shows it. It is a filter,
        unlike ``concepts``, which only bias the ranking. The search stays
        approximate, so a rare concept can return fewer than ``top_k`` items,
        or none; :meth:`recent` with the same ``concept`` lists them all.

        ``since`` / ``until`` bound the result by the time of each memory,
        inclusive at both ends: its ``occurred_at`` when the write gave one,
        otherwise when it was saved. Naive datetimes are read as UTC.
        ``order_by="recency"`` re-sorts the matched set newest-first, by the
        same time, without changing which entries matched. ``exclude_author``
        drops one author principal: the "everyone but me" read in a shared
        room.

        For "what happened lately" rather than "what do I know about X", use
        :meth:`recent`: search returns what MATCHES, so entries that exist but
        do not match are absent — correctly, but invisibly.
        """
        body: dict[str, Any] = {
            "query": query,
            "top_k": top_k,
            "min_relevance": min_relevance,
            "include_associations": include_associations,
        }
        if domain is not None:
            body["domain"] = domain
        if concepts:
            body["concepts"] = concepts
        if since is not None:
            body["since"] = _isoformat(since)
        if until is not None:
            body["until"] = _isoformat(until)
        if order_by is not None:
            body["order_by"] = order_by
        if exclude_author is not None:
            body["exclude_author"] = exclude_author
        if include_history:
            body["include_history"] = True
        if fingerprint is not None:
            body["fingerprint"] = fingerprint
        if diversity:
            body["diversity"] = diversity
        if concept is not None:
            body["concept"] = concept
        data = await self._request("POST", "/api/v1/memory/read", json=body)
        return ReadResponse.model_validate(data)

    async def recent(
        self,
        *,
        domain: str | None = None,
        since: datetime | str | None = None,
        until: datetime | str | None = None,
        exclude_author: str | None = None,
        limit: int = 20,
        cursor: str | None = None,
        include_history: bool = False,
        time_basis: Literal["event", "added"] | None = None,
        concept: str | None = None,
    ) -> RecentResponse:
        """List the newest entries first — no query, complete by construction.

        ``include_history=True`` includes superseded revisions in the feed,
        each carrying ``superseded_by``; by default the feed lists live tips.

        The temporal complement of :meth:`read`. Nothing is ranked away, so this
        is what to use when you need to be sure you are seeing everything:
        resuming after a break, catching up on a shared room, or auditing.

        Paged by cursor rather than truncated. When more entries exist the
        response carries ``next_cursor``; passing it back continues the listing
        with no skips and no duplicates even while writes are landing, which
        LIMIT/OFFSET cannot guarantee. An empty feed is a normal empty list.

        ``time_basis`` picks the time that orders the feed and that ``since``,
        ``until`` and ``cursor`` read. ``"event"``, the service's default, is
        when the thing happened: the entry's ``occurred_at`` when the write
        gave one, otherwise ``created_at``. ``"added"`` is when the entry was
        saved, its ``created_at``. To ask what is new since the last look, pass
        ``"added"``: by event time, an entry saved now about something older
        falls before ``since``.

        ``concept`` keeps only the entries that carry this concept, matched
        exactly, case included: pass it as an entry shows it.

        A cursor is only a position in the feed. It does not carry the filters,
        so pass the same arguments again with every page: without ``since``, for
        example, the next page runs past that bound. A cursor sent with the
        other ``time_basis`` is refused.
        """
        body: dict[str, Any] = {"limit": limit}
        if domain is not None:
            body["domain"] = domain
        if since is not None:
            body["since"] = _isoformat(since)
        if until is not None:
            body["until"] = _isoformat(until)
        if exclude_author is not None:
            body["exclude_author"] = exclude_author
        if cursor:
            body["cursor"] = cursor
        if include_history:
            body["include_history"] = True
        if time_basis is not None:
            body["time_basis"] = time_basis
        if concept is not None:
            body["concept"] = concept
        data = await self._request("POST", "/api/v1/memory/recent", json=body)
        return RecentResponse.model_validate(data)

    async def history(self, atom_id: UUID | str) -> HistoryResponse:
        """List the available revisions of one memory, oldest to newest.

        ``atom_id`` is the id of any of its revisions. A memory replaced with
        ``supersedes`` is kept, not deleted, and is listed here even when reads
        hide it. The current revision has ``is_head``. A memory that was never
        replaced is a list of one.

        Read ``truncated`` and ``dangling`` too. The service reads a limited
        number of revisions, so a long history comes back as a part, with
        ``truncated`` set. ``dangling`` lists revisions that are no longer
        available. When no revision has ``is_head``, the answer does not say
        which one is current.

        An id that is not a memory of this account is a :class:`MnemoError`
        with ``status`` 404. That includes entries of a shared room, which
        cannot be replaced and so have no history. A value that is not a UUID
        is a ``ValueError``, raised before any request.
        """
        # Parsed, not pasted: the id is a segment of the path, and "../stats"
        # or "x?y" would ask another route.
        path = f"/api/v1/memory/atoms/{UUID(str(atom_id))}/chain"
        data = await self._request("GET", path)
        return HistoryResponse.model_validate(data)

    async def graph(
        self,
        seeds: list[str],
        *,
        depth: int = 1,
        domain: str | None = None,
        min_weight: float | None = None,
        limit: int = 100,
    ) -> GraphResponse:
        """Bounded read of the concept-association graph around ``seeds``.

        Distinct from :meth:`read`'s ``expanded_concepts`` (names only,
        discarded weights): this returns the actual association edges —
        weight, valence, count, ``updated_at`` — for a caller-supplied
        neighbourhood, never the whole organization's graph. An unknown seed
        (or one whose edges all fall below ``min_weight``) simply contributes
        nothing: an all-unknown ``seeds`` list is an empty graph, not an
        error.

        ``seeds``: 1-20 concept names, each at most 200 characters. ``depth``:
        hop count from the seeds, 1-3. ``limit``: maximum edges returned,
        1-500. ``min_weight``: drop edges below this weight, must be >= 0
        when given.

        ``domain`` follows the same rule as :meth:`read`: an ``xroom:<room_id>``
        value resolves (after the membership/scope check) to that room's own
        storage bucket, so the graph is read from the room's edges instead of
        the caller's own — a real change of which org's edges get read, not a
        filter within one org. Any other value is inert.

        When ``min_weight`` is left unset and the requested ``depth`` is >= 2,
        the server floors every hop's weight at 0.05 (including hop 0) so an
        unfiltered multi-hop walk from a hub concept cannot fan out across the
        whole graph before ``limit`` applies; an explicit ``min_weight``
        (including ``0.0``) is honoured at every hop with no server override.
        The floor actually used is echoed back as
        :attr:`GraphResponse.min_weight_applied`.
        """
        body: dict[str, Any] = {"seeds": seeds, "depth": depth, "limit": limit}
        if domain is not None:
            body["domain"] = domain
        if min_weight is not None:
            body["min_weight"] = min_weight
        data = await self._request("POST", "/api/v1/memory/graph", json=body)
        return GraphResponse.model_validate(data)

    async def feedback(
        self,
        atom_ids: list[UUID | str],
        outcome: float,
        *,
        concepts: list[str] | None = None,
        query_concepts: list[str] | None = None,
        domain: str = "general",
    ) -> FeedbackResponse:
        """Report outcome (success/failure) for memories."""
        body: dict[str, Any] = {
            "atom_ids": [str(aid) for aid in atom_ids],
            "outcome": outcome,
            "domain": domain,
        }
        if concepts:
            body["concepts"] = concepts
        if query_concepts:
            body["query_concepts"] = query_concepts
        data = await self._request("POST", "/api/v1/memory/feedback", json=body)
        return FeedbackResponse.model_validate(data)

    async def stats(self) -> StatsResponse:
        """Get memory statistics."""
        data = await self._request("GET", "/api/v1/memory/stats")
        return StatsResponse.model_validate(data)

    async def health(self) -> HealthResponse:
        """Check API health."""
        data = await self._request("GET", "/api/v1/health")
        return HealthResponse.model_validate(data)

    # --- Internal ---

    async def _request(
        self,
        method: str,
        path: str,
        json: dict[str, Any] | None = None,
    ) -> Any:
        if not self._cb.can_execute():
            raise MnemoUnavailableError(
                f"Circuit breaker open (state: {self._cb.state})"
            )
        # can_execute() lets exactly one call out of "open", moving the breaker
        # to "half-open" as it does, with no await in between. So a half-open
        # breaker here means this call is that one probe, and every other call
        # is refused until it reports back, whatever happens to it below.
        probe = self._cb.state == "half-open"

        def is_retryable(e: Exception) -> bool:
            if isinstance(e, MnemoError) and e.retryable is not None:
                return e.retryable
            if isinstance(e, MnemoRateLimitError) and e.is_daily_limit:
                return False  # no wait shorter than the day lifts it
            if isinstance(e, MnemoRateLimitError):
                return True
            if isinstance(e, MnemoError) and e.status and e.status >= 500:
                return True
            return isinstance(e, (httpx.ConnectError, httpx.TimeoutException))

        async def attempt() -> Any:
            return await self._single_request(method, path, json)

        try:
            result = await retry_with_backoff(
                attempt,
                max_retries=self._max_retries,
                retryable_check=is_retryable,
            )
        except MnemoError as e:
            if _counts_towards_breaker(e):
                self._cb.on_failure()
            elif probe:
                # A caller error (401, 403, 404, 422, a quota 429) is still an
                # answer from the service, which is all a probe has to find
                # out. Close the breaker; the error still goes to the caller.
                self._cb.on_success()
            raise
        except BaseException:
            # No verdict on the service at all: the call was cancelled
            # (CancelledError is a BaseException, not an Exception) or failed
            # with something that is not an HTTP answer. A probe that ends this
            # way puts the breaker back to open, so a later call can probe
            # again. Re-raised unchanged.
            if probe:
                self._cb.on_abandoned()
            raise
        self._cb.on_success()
        return result

    async def _single_request(
        self,
        method: str,
        path: str,
        json: dict[str, Any] | None = None,
    ) -> Any:
        client = self._get_client()
        try:
            response = await client.request(method, path, json=json)
        except httpx.TimeoutException as e:
            raise MnemoUnavailableError(f"Request timeout after {self._timeout}s", e)
        except httpx.ConnectError as e:
            raise MnemoUnavailableError(f"Connection error: {e}", e)

        if response.status_code < 400:
            return response.json()

        detail, retryable, details = self._extract_error(response)

        if response.status_code == 401 or response.status_code == 403:
            auth_error = MnemoAuthError(detail)
            # One class for both, but the status is the one the server sent:
            # a 403 (a valid key without access) is not a 401 (no valid key).
            auth_error.status = response.status_code
            raise auth_error

        if response.status_code == 429:
            raise self._rate_limit_error(response, detail, retryable, details)

        raise MnemoError(detail, status=response.status_code, retryable=retryable)

    @staticmethod
    def _rate_limit_error(
        response: httpx.Response,
        detail: str,
        retryable: bool | None,
        details: dict[str, Any],
    ) -> MnemoRateLimitError:
        """Build the error for a 429, telling the daily limit apart.

        Three refusals share the status. Only the daily one carries a reset
        time and the day's numbers, and only for it is the message rewritten;
        the per-minute throttle and the plan refusals keep core's text.
        """
        retry_after = response.headers.get("Retry-After")
        reset_at = _parse_reset_at(
            details.get("reset_at"), response.headers.get("X-DailyLimit-Reset")
        )

        def build(message: str) -> MnemoRateLimitError:
            return MnemoRateLimitError(
                message,
                retry_after=float(retry_after) if retry_after else None,
                retryable=retryable,
                reset_at=reset_at,
                daily_limit=_wire_int(details.get("daily_limit")),
                daily_used=_wire_int(details.get("daily_used")),
            )

        error = build(detail)
        if error.is_daily_limit:
            error = build(_daily_limit_message(error, details.get("upgrade_url")))
        return error

    @staticmethod
    def _extract_error(response: httpx.Response) -> tuple[str, bool | None, dict[str, Any]]:
        """The message, core's ``retryable`` verdict, and the ``details`` object.

        ``details`` is ``{}`` when the body has none (or is not a JSON object),
        so a caller can read a key without checking first.
        """
        try:
            data = response.json()
            if not isinstance(data, dict):
                return str(data), None, {}
        except ValueError:
            return f"HTTP {response.status_code}", None, {}

        summary_value = data.get("detail") or data.get("message")
        summary = str(summary_value) if summary_value else ""
        specifics = _format_validation_errors(data, summary)
        if summary and specifics:
            message = f"{summary} ({specifics})"
        else:
            message = str(summary or specifics or data)
        retryable = data.get("retryable")
        details = data.get("details")
        return (
            message,
            retryable if isinstance(retryable, bool) else None,
            details if isinstance(details, dict) else {},
        )
