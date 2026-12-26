"""Tests for MnemoClient and AsyncMnemoClient.

Every test here talks to ``tests.keepalive_server``: a real socket, real
HTTP/1.1, real keep-alive. It used to talk to a transport mock, which opened no
socket and therefore reused no connection, and that blind spot is why the sync
client shipped 0.2.0 raising ``RuntimeError: Event loop is closed`` on every
second call with a green suite behind it. A double that cannot strand a
connection cannot see a bug about stranded connections.
"""

from __future__ import annotations

import asyncio
import socket
from collections.abc import AsyncIterator
from datetime import date, datetime, timedelta, timezone
from typing import Any
from uuid import UUID

import pytest

from mnemoverse import (
    AsyncMnemoClient,
    HistoryResponse,
    HistoryRevision,
    MnemoAuthError,
    MnemoClient,
    MnemoError,
    MnemoRateLimitError,
    MnemoUnavailableError,
    _retry,
)
from tests.keepalive_server import MockCore

ATOM_ID = "550e8400-e29b-41d4-a716-446655440000"


@pytest.fixture
async def client(core: MockCore) -> AsyncIterator[AsyncMnemoClient]:
    c = AsyncMnemoClient(
        api_key="mk_test_abc123",
        base_url=core.url,
        timeout=5.0,
        max_retries=0,  # no retries in tests
    )
    try:
        yield c
    finally:
        await c.close()


def test_explicit_api_key_wins_over_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MNEMOVERSE_API_KEY", "mk_env_key")
    client = AsyncMnemoClient(api_key="mk_explicit_key")

    assert client._api_key == "mk_explicit_key"


def test_api_key_falls_back_to_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MNEMOVERSE_API_KEY", "mk_env_key")
    client = AsyncMnemoClient()

    assert client._api_key == "mk_env_key"


def test_empty_string_api_key_is_treated_as_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty string is not a key — it falls through to the environment
    exactly like ``None``, matching the constructor docstring."""
    monkeypatch.setenv("MNEMOVERSE_API_KEY", "mk_env_key")
    client = AsyncMnemoClient(api_key="")

    assert client._api_key == "mk_env_key"


def test_missing_api_key_and_environment_raises_a_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MNEMOVERSE_API_KEY", raising=False)

    with pytest.raises(ValueError, match="api_key"):
        AsyncMnemoClient()

    monkeypatch.delenv("MNEMOVERSE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="MNEMOVERSE_API_KEY"):
        AsyncMnemoClient(api_key="")


def test_sync_client_also_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """MnemoClient forwards to AsyncMnemoClient, which resolves the key —
    the fallback must not be duplicated (or missed) in the sync wrapper."""
    monkeypatch.setenv("MNEMOVERSE_API_KEY", "mk_env_key")
    client = MnemoClient()

    assert client._async_client._api_key == "mk_env_key"


async def test_async_client_sends_the_env_resolved_key_on_the_wire(
    monkeypatch: pytest.MonkeyPatch, core: MockCore
) -> None:
    """The prior tests only checked the private ``_api_key`` attribute; this
    checks what actually reaches the network. The client has no
    ``Authorization`` header: it authenticates with ``X-Api-Key``."""
    monkeypatch.setenv("MNEMOVERSE_API_KEY", "mk_env_key")
    client = AsyncMnemoClient(base_url=core.url)
    core.respond(
        path="/api/v1/health",
        json={"status": "ok", "database": True, "version": "1.0.0"},
    )

    try:
        await client.health()
    finally:
        await client.close()

    assert core.requests[-1].header("X-Api-Key") == "mk_env_key"


def test_sync_client_sends_the_env_resolved_key_on_the_wire(
    monkeypatch: pytest.MonkeyPatch, core: MockCore
) -> None:
    """Same check through the sync wrapper, which routes every call through
    the same ``AsyncMnemoClient``: the header must carry the resolved key
    here too, not just the attribute the wrapper forwards."""
    monkeypatch.setenv("MNEMOVERSE_API_KEY", "mk_env_key")
    core.respond(
        path="/api/v1/health",
        json={"status": "ok", "database": True, "version": "1.0.0"},
    )

    with MnemoClient(base_url=core.url) as client:
        client.health()

    assert core.requests[-1].header("X-Api-Key") == "mk_env_key"


async def test_write(client: AsyncMnemoClient, core: MockCore) -> None:
    core.respond(
        path="/api/v1/memory/write",
        json={
            "stored": True,
            "atom_id": ATOM_ID,
            "importance": 0.85,
            "reason": "novel insight",
        },
    )

    result = await client.write("test memory", concepts=["test"])

    assert result.stored is True
    assert str(result.atom_id) == ATOM_ID
    assert result.importance == 0.85


@pytest.mark.parametrize("use_async", [True, False])
async def test_write_response_parses_superseded(use_async: bool, core: MockCore) -> None:
    """WriteResponseSchema: `superseded` is "[a]lways present; [] when
    supersedes was omitted or empty". A write that DID supersede something
    must parse the ids it superseded back out, through both clients."""
    superseded_id = "550e8400-e29b-41d4-a716-446655440003"
    core.respond(
        path="/api/v1/memory/write",
        json={
            "stored": True,
            "atom_id": ATOM_ID,
            "importance": 0.9,
            "reason": "correction",
            "superseded": [superseded_id],
        },
    )

    if use_async:
        async_client = AsyncMnemoClient(base_url=core.url, api_key="mk_test", max_retries=0)
        try:
            result = await async_client.write("corrected memory", supersedes=[superseded_id])
        finally:
            await async_client.close()
    else:
        with MnemoClient(base_url=core.url, api_key="mk_test", max_retries=0) as sync_client:
            result = sync_client.write("corrected memory", supersedes=[superseded_id])

    assert [str(sid) for sid in result.superseded] == [superseded_id]


# --- write() when the engine does not store ---------------------------------
#
# A write the engine declines is an answer, not an error: HTTP 200 with
# ``stored: false`` and a ``reason``. Which check declined it depends on the
# organization's admission policy: the novelty check (too close to a memory
# already stored in the domain) or the exact-duplicate check (the same text is
# already live there). The bodies are the engine's own, from mnemoverse-core
# main at 8b7c875 (2026-12-17): ``WriteResponseSchema`` in ``api/schemas.py``,
# the reasons from ``core/memory_engine.py``. Until now the only
# ``stored: false`` in this suite was one item of a batch.

_NOT_STORED_BY_NOVELTY: dict[str, object] = {
    "stored": False,
    "atom_id": None,
    "importance": 0.042,
    "reason": "Below importance threshold (0.042 < 0.1)",
    "duplicate_of": None,
    "superseded": [],
}
_NOT_STORED_AS_DUPLICATE: dict[str, object] = {
    "stored": False,
    "atom_id": None,
    "importance": 1.0,
    "reason": "exact_duplicate",
    "duplicate_of": "550e8400-e29b-41d4-a716-446655440009",  # the atom that already has the text
    "superseded": [],
}


@pytest.mark.parametrize("use_async", [True, False])
@pytest.mark.parametrize(
    "body",
    [_NOT_STORED_BY_NOVELTY, _NOT_STORED_AS_DUPLICATE],
    ids=["novelty", "exact_duplicate"],
)
async def test_write_not_stored_is_a_result_not_an_error(
    body: dict[str, object], use_async: bool, core: MockCore
) -> None:
    """``write()`` returns it: nothing is raised, and nothing is retried.

    The caller reads ``stored`` and ``reason`` to learn that the memory was
    not kept and why. The clients here do retry (``max_retries=2``), so a
    refusal mistaken for a failure would show up as a second request.
    """
    core.respond(path="/api/v1/memory/write", json=body)

    if use_async:
        async_client = AsyncMnemoClient(base_url=core.url, api_key="mk_test", max_retries=2)
        try:
            result = await async_client.write("something said before")
        finally:
            await async_client.close()
    else:
        with MnemoClient(base_url=core.url, api_key="mk_test", max_retries=2) as sync_client:
            result = sync_client.write("something said before")

    assert result.stored is False
    assert result.reason == body["reason"]
    assert result.atom_id is None
    assert result.importance == body["importance"]
    assert result.superseded == []
    # The id of the memory that already has the text, and only for that refusal.
    duplicate_of = None if result.duplicate_of is None else str(result.duplicate_of)
    assert duplicate_of == body["duplicate_of"]
    assert len(core.requests) == 1


@pytest.mark.parametrize("use_async", [True, False])
async def test_write_not_stored_survives_fields_this_sdk_does_not_know(
    use_async: bool, core: MockCore
) -> None:
    """A newer engine may say more than ``WriteResponse`` declares.

    The two fields added below are made up, one of them nested. Neither may
    break the parsing of the fields the SDK does read.
    """
    core.respond(
        path="/api/v1/memory/write",
        json={
            **_NOT_STORED_AS_DUPLICATE,
            "admission": {"policy": "exact_duplicate", "compared": 1},
            "hint": None,
        },
    )

    if use_async:
        async_client = AsyncMnemoClient(base_url=core.url, api_key="mk_test", max_retries=0)
        try:
            result = await async_client.write("something said before")
        finally:
            await async_client.close()
    else:
        with MnemoClient(base_url=core.url, api_key="mk_test", max_retries=0) as sync_client:
            result = sync_client.write("something said before")

    assert result.stored is False
    assert result.reason == "exact_duplicate"
    assert result.atom_id is None
    assert result.superseded == []


_SUPERSEDES_IDS = [
    UUID("550e8400-e29b-41d4-a716-446655440001"),  # a UUID object, like feedback's atom_ids
    "550e8400-e29b-41d4-a716-446655440002",  # and a plain string — both must serialize
]


@pytest.mark.parametrize("use_async", [True, False])
async def test_write_sends_supersedes_when_given(use_async: bool, core: MockCore) -> None:
    """`supersedes` marks this write as the correction for earlier atoms — the
    request body must carry it, as a list of strings, through both the async
    client and the sync wrapper."""
    core.respond(
        path="/api/v1/memory/write",
        json={"stored": True, "atom_id": ATOM_ID, "importance": 0.9, "reason": "correction"},
    )

    if use_async:
        async_client = AsyncMnemoClient(base_url=core.url, api_key="mk_test", max_retries=0)
        try:
            await async_client.write("corrected memory", supersedes=_SUPERSEDES_IDS)
        finally:
            await async_client.close()
    else:
        with MnemoClient(base_url=core.url, api_key="mk_test", max_retries=0) as sync_client:
            sync_client.write("corrected memory", supersedes=_SUPERSEDES_IDS)

    sent = core.requests[-1].json()
    assert sent["supersedes"] == [
        "550e8400-e29b-41d4-a716-446655440001",
        "550e8400-e29b-41d4-a716-446655440002",
    ]


@pytest.mark.parametrize("use_async", [True, False])
async def test_write_omits_supersedes_when_not_given(use_async: bool, core: MockCore) -> None:
    """Absent `supersedes` must be absent from the body, not sent as null or
    `[]` — the server treats present-but-empty/null differently from omitted
    in some places, matching how the other optional write() fields behave."""
    core.respond(
        path="/api/v1/memory/write",
        json={"stored": True, "atom_id": ATOM_ID, "importance": 0.5, "reason": "novel insight"},
    )

    if use_async:
        async_client = AsyncMnemoClient(base_url=core.url, api_key="mk_test", max_retries=0)
        try:
            await async_client.write("plain memory")
        finally:
            await async_client.close()
    else:
        with MnemoClient(base_url=core.url, api_key="mk_test", max_retries=0) as sync_client:
            sync_client.write("plain memory")

    sent = core.requests[-1].json()
    assert "supersedes" not in sent


async def test_write_batch_item_with_supersedes_passes_through(
    client: AsyncMnemoClient, core: MockCore
) -> None:
    """`write_batch` takes raw dicts and forwards them as-is — it has no typed
    per-item model to update. A `supersedes` key on an item must still reach
    the wire unchanged: the server (not the SDK) is what rejects it with 422,
    per `POST /memory/write-batch`'s contract ("not accepted on either batch
    route")."""
    core.respond(
        path="/api/v1/memory/write-batch",
        json={
            "total_count": 1,
            "stored_count": 0,
            "results": [
                {"index": 0, "stored": False, "error": "supersedes not accepted on write_batch"}
            ],
        },
    )

    item = {"content": "batched", "supersedes": ["550e8400-e29b-41d4-a716-446655440001"]}
    await client.write_batch([item])

    sent = core.requests[-1].json()
    assert sent["items"][0]["supersedes"] == ["550e8400-e29b-41d4-a716-446655440001"]


async def test_read(client: AsyncMnemoClient, core: MockCore) -> None:
    core.respond(
        path="/api/v1/memory/read",
        json={
            "items": [
                {
                    "atom_id": ATOM_ID,
                    "content": "test memory",
                    "relevance": 0.92,
                    "similarity": 0.87,
                    "valence": 0.5,
                    "importance": 0.85,
                    "source": "semantic",
                    "concepts": ["test"],
                    "domain": "general",
                    "metadata": {},
                }
            ],
            "episodic_hit": False,
            "query_concepts": ["test"],
            "expanded_concepts": ["test"],
            "search_time_ms": 12.5,
        },
    )

    result = await client.read("test query")

    assert len(result.items) == 1
    assert result.items[0].content == "test memory"
    assert result.search_time_ms == 12.5


async def test_feedback(client: AsyncMnemoClient, core: MockCore) -> None:
    core.respond(
        path="/api/v1/memory/feedback",
        json={"updated_count": 1, "avg_valence": 0.8, "coactivation_edges": 3},
    )

    result = await client.feedback(atom_ids=[ATOM_ID], outcome=1.0)

    assert result.updated_count == 1
    assert result.avg_valence == 0.8


async def test_stats(client: AsyncMnemoClient, core: MockCore) -> None:
    core.respond(
        path="/api/v1/memory/stats",
        json={
            "total_atoms": 100,
            "episodes": 80,
            "prototypes": 15,
            "singletons": 5,
            "hebbian_edges": 250,
            "episodic_fingerprints": 10,
            "domains": ["general", "engineering"],
            "avg_valence": 0.3,
            "avg_importance": 0.6,
        },
    )

    result = await client.stats()

    assert result.total_atoms == 100
    assert "engineering" in result.domains


async def test_health(client: AsyncMnemoClient, core: MockCore) -> None:
    core.respond(
        path="/api/v1/health",
        json={"status": "ok", "database": True, "version": "1.0.0"},
    )

    result = await client.health()

    assert result.status == "ok"
    assert result.database is True


@pytest.mark.parametrize("status", [401, 403])
async def test_auth_error(status: int, client: AsyncMnemoClient, core: MockCore) -> None:
    """401 and 403 are both MnemoAuthError, and each reports its own status.

    Up to 0.5.1 a 403 (a valid key without access) came back with
    ``status == 401``, so a caller could not tell it from a missing key.
    """
    core.respond(path="/api/v1/memory/read", status=status, json={"detail": "Invalid API key"})

    with pytest.raises(MnemoAuthError) as exc_info:
        await client.read("test")

    assert exc_info.value.status == status
    assert exc_info.value.retryable is False


async def test_rate_limit_error(client: AsyncMnemoClient, core: MockCore) -> None:
    core.respond(
        path="/api/v1/memory/read",
        status=429,
        json={"detail": "Rate limit exceeded"},
        headers={"Retry-After": "60"},
    )

    with pytest.raises(MnemoRateLimitError) as exc_info:
        await client.read("test")

    assert exc_info.value.retry_after == 60.0


async def test_wire_non_retryable_rate_limit_is_not_retried(core: MockCore) -> None:
    """Core can use 429 for a permanent quota rejection, not just throttling.

    The wire-level ``retryable`` flag is the authority: retrying a permanent
    rejection wastes requests and turns the useful API error into a breaker
    failure.
    """
    core.respond(
        path="/api/v1/memory/read",
        status=429,
        json={"message": "Quota exhausted", "retryable": False},
    )
    retrying_client = AsyncMnemoClient(
        api_key="mk_test_abc123",
        base_url=core.url,
        max_retries=2,
    )

    try:
        with pytest.raises(MnemoRateLimitError) as exc_info:
            await retrying_client.read("test")
    finally:
        await retrying_client.close()

    assert exc_info.value.retryable is False
    assert len(core.requests) == 1


async def test_wire_non_retryable_rate_limits_do_not_open_breaker(
    client: AsyncMnemoClient, core: MockCore
) -> None:
    """Five permanent quota rejections must not suppress a valid sixth call."""
    for _ in range(5):
        core.respond(
            path="/api/v1/memory/write",
            status=429,
            json={"message": "Quota exhausted", "retryable": False},
        )
    core.respond(
        path="/api/v1/memory/write",
        json={
            "stored": True,
            "atom_id": ATOM_ID,
            "importance": 0.85,
            "reason": "novel insight",
        },
    )

    for _ in range(5):
        with pytest.raises(MnemoRateLimitError):
            await client.write("rejected by quota")

    result = await client.write("accepted after quota changes")

    assert result.stored is True
    assert len(core.requests) == 6


async def test_rate_limit_without_wire_retryable_keeps_legacy_retry(core: MockCore) -> None:
    """Older Core responses omit the flag; status 429 must still retry."""
    for _ in range(2):
        core.respond(
            path="/api/v1/memory/read",
            status=429,
            json={"detail": "Rate limit exceeded"},
        )
    retrying_client = AsyncMnemoClient(
        api_key="mk_test_abc123",
        base_url=core.url,
        max_retries=1,
    )

    try:
        with pytest.raises(MnemoRateLimitError) as exc_info:
            await retrying_client.read("test")
    finally:
        await retrying_client.close()

    assert exc_info.value.retryable is None
    assert len(core.requests) == 2


# --- The three kinds of 429 -------------------------------------------------
#
# One status, three different refusals, and the caller has to do something
# different about each: wait a moment (per-minute), stop until 00:00 UTC
# (daily), or upgrade (stored-memory limit, or a plan state that blocks
# writes). Up to 0.5.2 the daily one could be recognised only by
# ``retryable is False``, which the stored-memory refusal shares, and its
# ``retry_after`` is the time to the next UTC midnight: a caller that slept on
# it slept for up to 24 hours.
#
# Bodies and headers below are the engine's own, copied from mnemoverse-core
# main at 8b7c875 (2026-12-17): ``api/usage.py`` ``_limit_reached`` for the
# daily limit, ``api/rate_limit.py`` for the per-minute one,
# ``api/subscription_guard.py`` ``_reject`` for the other two.

_UPGRADE_URL = "https://console.mnemoverse.com/dashboard/usage"
_DAILY_RESET = datetime(2026, 12, 18, tzinfo=timezone.utc)  # the next 00:00 UTC
_DAILY_RESET_ISO = _DAILY_RESET.isoformat()  # "2026-12-18T00:00:00+00:00", as core sends it
_DAILY_RESET_HEADER = str(int(_DAILY_RESET.timestamp()))  # Unix seconds, as core sends it
_SECONDS_TO_RESET = "13219"  # 20:19:41 UTC to midnight: a wait nobody should sit out

_DAILY_LIMIT_MESSAGE = (
    "Daily limit used up (1000/1000). It resets at 00:00 UTC on 2026-12-18. "
    f"Upgrade to continue now: {_UPGRADE_URL}"
)


def _daily_limit_body(reset_at: Any = _DAILY_RESET_ISO) -> dict[str, Any]:
    return {
        "code": "RATE_LIMITED",
        "message": f"Daily limit reached (1000/1000). Upgrade at {_UPGRADE_URL}",
        "requestId": "req_daily",
        "retryable": False,
        "details": {
            "daily_limit": 1000,
            "daily_used": 1000,
            "upgrade_url": _UPGRADE_URL,
            "reset_at": reset_at,
        },
    }


def _daily_limit_headers(reset: str | None = _DAILY_RESET_HEADER) -> dict[str, str]:
    headers = {
        "Retry-After": _SECONDS_TO_RESET,
        "X-DailyLimit-Limit": "1000",
        "X-DailyLimit-Used": "1000",
        "X-DailyLimit-Remaining": "0",
    }
    if reset is not None:
        headers["X-DailyLimit-Reset"] = reset
    return headers


async def _refused_write(
    use_async: bool, core: MockCore, *, max_retries: int = 0
) -> MnemoRateLimitError:
    """The error a write raises when core answers 429, through either client."""
    if use_async:
        async_client = AsyncMnemoClient(
            base_url=core.url, api_key="mk_test", max_retries=max_retries
        )
        try:
            with pytest.raises(MnemoRateLimitError) as exc_info:
                await async_client.write("one more memory")
        finally:
            await async_client.close()
    else:
        sync_client = MnemoClient(base_url=core.url, api_key="mk_test", max_retries=max_retries)
        with sync_client, pytest.raises(MnemoRateLimitError) as exc_info:
            sync_client.write("one more memory")
    return exc_info.value


@pytest.mark.parametrize("use_async", [True, False])
async def test_daily_limit_429_is_told_apart_and_says_when_it_resets(
    use_async: bool, core: MockCore
) -> None:
    core.respond(
        path="/api/v1/memory/write",
        status=429,
        json=_daily_limit_body(),
        headers=_daily_limit_headers(),
    )

    error = await _refused_write(use_async, core)

    assert error.is_daily_limit is True
    assert error.reset_at == _DAILY_RESET
    # Timezone-aware, in UTC: a naive datetime would compare wrongly against
    # the caller's own clock.
    assert error.reset_at is not None
    assert error.reset_at.utcoffset() == timedelta(0)
    assert error.daily_limit == 1000
    assert error.daily_used == 1000
    # What was already there keeps its meaning.
    assert error.status == 429
    assert error.retryable is False
    assert error.retry_after == float(_SECONDS_TO_RESET)
    # In words: used up, when it comes back, how to continue now. Nothing
    # destructive is suggested.
    assert error.message == _DAILY_LIMIT_MESSAGE
    assert str(error) == _DAILY_LIMIT_MESSAGE


@pytest.mark.parametrize("use_async", [True, False])
async def test_per_minute_429_is_not_the_daily_limit(use_async: bool, core: MockCore) -> None:
    """The throttle a short wait cures. ``X-RateLimit-Reset`` is when the
    minute window frees up, not when a daily limit resets, so it is not read."""
    core.respond(
        path="/api/v1/memory/write",
        status=429,
        json={
            "code": "RATE_LIMITED",
            "message": "Rate limit exceeded (60/min)",
            "requestId": "req_minute",
            "retryable": True,
            "details": None,
        },
        headers={
            "Retry-After": "37",
            "X-RateLimit-Limit": "60",
            "X-RateLimit-Remaining": "0",
            "X-RateLimit-Reset": "1797538818",
        },
    )

    error = await _refused_write(use_async, core)

    assert error.is_daily_limit is False
    assert error.reset_at is None
    assert error.daily_limit is None
    assert error.daily_used is None
    assert error.retryable is True
    assert error.retry_after == 37.0
    assert error.message == "Rate limit exceeded (60/min)"


@pytest.mark.parametrize("use_async", [True, False])
@pytest.mark.parametrize(
    ("status", "reason", "message"),
    [
        (
            "over_limit",
            "atom_limit_exceeded",
            "Atom limit exceeded (10,000). Upgrade to continue. Reads continue to work.",
        ),
        (
            "suspended",
            "subscription_suspended",
            (
                "Writes are paused on this account. If a payment is overdue, pay it "
                "at https://console.mnemoverse.com/dashboard/usage; for anything "
                "else contact support@mnemoverse.com. Reads continue to work."
            ),
        ),
    ],
)
async def test_stored_memory_and_subscription_429_carry_no_reset_time(
    status: str, reason: str, message: str, use_async: bool, core: MockCore
) -> None:
    """Not retryable either, which is why ``retryable is False`` alone never
    told the daily limit apart. No reset time: waiting does not lift these."""
    core.respond(
        path="/api/v1/memory/write",
        status=429,
        json={
            "code": "RATE_LIMITED",
            "message": message,
            "requestId": "req_plan",
            "retryable": False,
            "details": {
                "tier": "free",
                "status": status,
                "reason": reason,
                "grace_until": None,
                "upgrade_url": _UPGRADE_URL,
            },
        },
    )

    error = await _refused_write(use_async, core)

    assert error.is_daily_limit is False
    assert error.reset_at is None
    assert error.daily_limit is None
    assert error.daily_used is None
    assert error.retryable is False
    assert error.retry_after is None
    assert error.message == message


@pytest.mark.parametrize("unparsable", ["tomorrow", "", 1797552000, None])
async def test_daily_limit_reset_at_falls_back_to_the_header(
    unparsable: Any, core: MockCore
) -> None:
    """``details.reset_at`` is read first; when it cannot be read as an ISO
    8601 time, ``X-DailyLimit-Reset`` (Unix seconds) says the same thing."""
    core.respond(
        path="/api/v1/memory/write",
        status=429,
        json=_daily_limit_body(reset_at=unparsable),
        headers=_daily_limit_headers(),
    )

    error = await _refused_write(True, core)

    assert error.is_daily_limit is True
    assert error.reset_at == _DAILY_RESET
    assert error.reset_at is not None
    assert error.reset_at.utcoffset() == timedelta(0)
    assert error.message == _DAILY_LIMIT_MESSAGE


async def test_daily_limit_with_no_readable_reset_time_is_still_the_daily_limit(
    core: MockCore,
) -> None:
    """Neither the body nor the header gives a time. The error is still
    raised as what it is, with ``reset_at`` of ``None`` and no invented date."""
    core.respond(
        path="/api/v1/memory/write",
        status=429,
        json=_daily_limit_body(reset_at="tomorrow"),
        headers=_daily_limit_headers(reset="soon"),
    )

    error = await _refused_write(True, core)

    assert error.is_daily_limit is True
    assert error.reset_at is None
    assert error.daily_limit == 1000
    assert error.daily_used == 1000
    assert error.message == (
        "Daily limit used up (1000/1000). It resets at 00:00 UTC. "
        f"Upgrade to continue now: {_UPGRADE_URL}"
    )


@pytest.mark.parametrize("body", [{"detail": "Too Many Requests"}, "Too Many Requests"])
async def test_daily_limit_is_recognised_from_the_reset_header_alone(
    body: Any, core: MockCore
) -> None:
    """A body that lost its ``details`` on the way (a proxy that rewrites
    error bodies, say) still leaves the header core sends only with the daily
    refusal."""
    core.respond(
        path="/api/v1/memory/write",
        status=429,
        json=body,
        headers=_daily_limit_headers(),
    )

    error = await _refused_write(True, core, max_retries=3)

    assert error.is_daily_limit is True
    assert error.reset_at == _DAILY_RESET
    assert error.daily_limit is None
    assert len(core.requests) == 1  # raised at once, although no body said retryable: false
    assert error.daily_used is None
    assert error.retry_after == float(_SECONDS_TO_RESET)
    assert error.message == (
        "Daily limit used up. It resets at 00:00 UTC on 2026-12-18. "
        f"Upgrade to continue now: {_UPGRADE_URL}"
    )


async def test_an_unreadable_reset_header_alone_changes_nothing(core: MockCore) -> None:
    core.respond(
        path="/api/v1/memory/write",
        status=429,
        json={"detail": "Too Many Requests"},
        headers={"Retry-After": "5", "X-DailyLimit-Reset": "soon"},
    )

    error = await _refused_write(True, core)

    assert error.is_daily_limit is False
    assert error.reset_at is None
    assert error.retry_after == 5.0
    assert error.message == "Too Many Requests"


@pytest.mark.parametrize(
    "reset_at",
    [
        "2026-12-18T00:00:00Z",  # the Z suffix, which Python 3.10 does not parse by itself
        "2026-12-18T00:00:00",  # no offset: the quota day is a UTC day
        "2026-12-18T01:00:00+01:00",  # another offset: the same instant, reported in UTC
    ],
)
async def test_daily_limit_reset_at_is_always_utc(reset_at: str, core: MockCore) -> None:
    core.respond(
        path="/api/v1/memory/write",
        status=429,
        json=_daily_limit_body(reset_at=reset_at),
        # No header to fall back on: the body value itself has to be read.
        headers=_daily_limit_headers(reset=None),
    )

    error = await _refused_write(True, core)

    assert error.reset_at == _DAILY_RESET
    assert error.reset_at is not None
    assert error.reset_at.utcoffset() == timedelta(0)
    assert error.message == _DAILY_LIMIT_MESSAGE


class _RecordedSleep:
    """Stands in for ``asyncio`` inside ``mnemoverse._retry`` only.

    The backoff waits through ``asyncio.sleep``; this records every wait it
    asks for and returns at once. Replacing the name in that one module leaves
    the real ``asyncio.sleep`` alone for everything else on the loop.
    """

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def sleep(self, delay: float) -> None:
        self.delays.append(delay)


@pytest.mark.parametrize("use_async", [True, False])
async def test_daily_limit_429_is_not_retried_and_never_slept_on(
    use_async: bool, core: MockCore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A regression pin, green before this change as well as after.

    ``Retry-After`` on the daily refusal is hours. The built-in retry must
    neither wait it out nor spend the remaining attempts on a refusal that
    cannot change before 00:00 UTC: one request, no sleep at all.
    """
    sleeps = _RecordedSleep()
    monkeypatch.setattr(_retry, "asyncio", sleeps)
    core.respond(
        path="/api/v1/memory/write",
        status=429,
        json=_daily_limit_body(),
        headers=_daily_limit_headers(),
    )

    error = await _refused_write(use_async, core, max_retries=3)

    assert error.retryable is False
    assert sleeps.delays == []
    assert len(core.requests) == 1


async def test_backoff_never_waits_longer_than_its_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """The second half of the same pin: the backoff does not read
    ``Retry-After``. Even for an error that is retried, each wait is the
    exponential delay capped at two seconds, never the hours a daily refusal
    names."""
    sleeps = _RecordedSleep()
    monkeypatch.setattr(_retry, "asyncio", sleeps)

    async def always_limited() -> None:
        raise MnemoRateLimitError(retry_after=86_400.0)

    with pytest.raises(MnemoRateLimitError):
        await _retry.retry_with_backoff(
            always_limited, max_retries=8, retryable_check=lambda exc: True
        )

    assert len(sleeps.delays) == 8
    assert max(sleeps.delays) == 2.0


def test_rate_limit_error_constructor_stays_backward_compatible() -> None:
    """The three arguments that existed keep their position and meaning; the
    new ones are keyword-only and default to "the server did not say"."""
    bare = MnemoRateLimitError()
    assert bare.message == "Rate limit exceeded"
    assert (bare.status, bare.retry_after, bare.retryable) == (429, None, None)
    assert (bare.reset_at, bare.daily_limit, bare.daily_used) == (None, None, None)
    assert bare.is_daily_limit is False

    positional = MnemoRateLimitError("slow down", 5.0, True)
    assert (positional.message, positional.retry_after, positional.retryable) == (
        "slow down",
        5.0,
        True,
    )
    assert positional.is_daily_limit is False

    daily = MnemoRateLimitError("used up", reset_at=_DAILY_RESET, daily_limit=1000, daily_used=1000)
    assert daily.is_daily_limit is True
    assert daily.reset_at == _DAILY_RESET


async def test_client_errors_do_not_open_the_circuit_breaker(
    client: AsyncMnemoClient, core: MockCore
) -> None:
    """Five rejected writes must not stop the sixth valid one from going out.

    A 400 says the request was wrong, not that the service is down. Counting it
    as a breaker failure reproduces the 2026-08-11 symptom exactly: after the
    fifth over-length write the SDK stops issuing HTTP for 30s, blames the
    service ("Circuit breaker open"), and leaves no server-side trace of the
    writes it swallowed. mnemoverse-chat/packages/core-sdk/src/client.ts:175-178
    already answers this the right way; this SDK answered it the other way.
    """
    over_length = {
        "code": "VALIDATION_ERROR",
        "message": "Request validation failed",
        "requestId": "req_probe",
        "retryable": False,
        "details": {
            "errors": [
                {
                    "loc": ["body", "content"],
                    "msg": "String should have at most 10000 characters",
                    "type": "string_too_long",
                }
            ]
        },
    }
    for _ in range(5):
        core.respond(path="/api/v1/memory/write", status=400, json=over_length)
    core.respond(
        path="/api/v1/memory/write",
        json={
            "stored": True,
            "atom_id": ATOM_ID,
            "importance": 0.85,
            "reason": "novel insight",
        },
    )

    for _ in range(5):
        with pytest.raises(MnemoError):
            await client.write("x" * 10_001)

    result = await client.write("a perfectly good memory")

    assert result.stored is True
    # Six requests, not five: the sixth must actually reach the wire.
    assert len(core.requests) == 6


async def test_server_errors_still_open_the_circuit_breaker(
    client: AsyncMnemoClient, core: MockCore
) -> None:
    """The other side of the same rule, pinned so the fix above cannot overshoot.

    Green before the fix as well as after — it is a regression pin, not a proof.
    """
    for _ in range(5):
        core.respond(
            path="/api/v1/health",
            status=500,
            json={"code": "INTERNAL", "message": "boom", "retryable": True},
        )

    for _ in range(5):
        with pytest.raises(MnemoError):
            await client.health()

    with pytest.raises(MnemoUnavailableError, match="Circuit breaker open"):
        await client.health()

    assert len(core.requests) == 5


async def test_non_retryable_server_errors_still_open_the_circuit_breaker(
    core: MockCore,
) -> None:
    """A wire retry instruction does not redefine service health.

    A permanent 500 should not be retried, but five independent 500 responses
    are still evidence that Core is unhealthy and must open the breaker.
    """
    for _ in range(5):
        core.respond(
            path="/api/v1/health",
            status=500,
            json={"message": "Permanent server failure", "retryable": False},
        )
    retrying_client = AsyncMnemoClient(
        api_key="mk_test_abc123",
        base_url=core.url,
        max_retries=2,
    )

    try:
        for _ in range(5):
            with pytest.raises(MnemoError) as exc_info:
                await retrying_client.health()
            assert exc_info.value.retryable is False

        with pytest.raises(MnemoUnavailableError, match="Circuit breaker open"):
            await retrying_client.health()
    finally:
        await retrying_client.close()

    # One request per call proves retryable=false still controls retries.
    assert len(core.requests) == 5


# --- The half-open probe ---------------------------------------------------
#
# After 30s open, the breaker lets ONE call through (the probe) and refuses
# every other call until the probe reports back. Up to 0.5.1 a probe reported
# back only on success or on a failure that counts; a probe answered with a
# 4xx, cancelled, or failing with an exception that is not an HTTP answer
# reported nothing, and the breaker refused every call from then on, with the
# service up, until the process restarted.

_RESET_TIMEOUT = 30.0  # the client's documented "30s half-open"


class _BreakerClock:
    """The clock the circuit breaker reads, stepped by hand.

    Replaces ``time`` in ``mnemoverse._retry`` only, not ``time.monotonic``
    itself: the event loop schedules on the real ``time.monotonic`` and has to
    keep doing so.
    """

    def __init__(self) -> None:
        self._now = 1_000.0

    def monotonic(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


@pytest.fixture
def breaker_clock(monkeypatch: pytest.MonkeyPatch) -> _BreakerClock:
    clock = _BreakerClock()
    monkeypatch.setattr(_retry, "time", clock)
    return clock


async def _open_the_breaker(client: AsyncMnemoClient, core: MockCore) -> None:
    """Five server errors in a row: the breaker opens, the sixth call never leaves."""
    for _ in range(5):
        core.respond(
            path="/api/v1/health",
            status=500,
            json={"code": "INTERNAL", "message": "boom", "retryable": True},
        )
    for _ in range(5):
        with pytest.raises(MnemoError):
            await client.health()
    with pytest.raises(MnemoUnavailableError, match="Circuit breaker open"):
        await client.health()
    assert len(core.requests) == 5


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (401, MnemoAuthError),
        (403, MnemoAuthError),
        (404, MnemoError),
        (422, MnemoError),
    ],
)
async def test_half_open_probe_answered_with_a_client_error_closes_the_breaker(
    status: int,
    error_type: type[MnemoError],
    client: AsyncMnemoClient,
    core: MockCore,
    breaker_clock: _BreakerClock,
) -> None:
    """A 4xx is an answer, and an answer is all a probe has to get.

    The caller still gets the error. The breaker closes, so the next call goes
    out. Before the fix the next call raised "Circuit breaker open (state:
    half-open)" without reaching the wire, and so did every call after it.
    """
    await _open_the_breaker(client, core)
    breaker_clock.advance(_RESET_TIMEOUT)
    core.respond(path="/api/v1/health", status=status, json={"detail": "rejected"})

    with pytest.raises(error_type):
        await client.health()

    result = await client.health()

    assert result.status == "ok"
    # Seven, not six: the call after the probe reached the wire.
    assert len(core.requests) == 7


def test_sync_client_recovers_when_a_half_open_probe_gets_a_client_error(
    core: MockCore, breaker_clock: _BreakerClock
) -> None:
    """The same through MnemoClient, which shares the async client's breaker."""
    for _ in range(5):
        core.respond(
            path="/api/v1/health",
            status=500,
            json={"code": "INTERNAL", "message": "boom", "retryable": True},
        )
    core.respond(path="/api/v1/health", status=404, json={"detail": "not here"})

    with MnemoClient(base_url=core.url, api_key="mk_test", max_retries=0) as sync_client:
        for _ in range(5):
            with pytest.raises(MnemoError):
                sync_client.health()
        with pytest.raises(MnemoUnavailableError, match="Circuit breaker open"):
            sync_client.health()

        breaker_clock.advance(_RESET_TIMEOUT)
        with pytest.raises(MnemoError) as exc_info:
            sync_client.health()
        assert exc_info.value.status == 404

        assert sync_client.health().status == "ok"

    assert len(core.requests) == 7


async def test_half_open_probe_cancelled_puts_the_breaker_back_to_open(
    client: AsyncMnemoClient,
    core: MockCore,
    breaker_clock: _BreakerClock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancelled probe returns the breaker to open, with a fresh 30s, not stuck half-open.

    ``asyncio.CancelledError`` is a BaseException, so an ``except MnemoError``
    never sees it: a probe cancelled by a caller's ``wait_for`` timeout or a
    shutting-down task group used to leave the breaker half-open for good.

    The hang is injected one level above the socket, in ``_single_request``.
    The stand-in core answers at once, and making it hold an answer back means
    a handler thread later writing into a socket the cancelled client has
    already closed. The breaker's admission of the probe and the cancellation
    are both real.
    """
    await _open_the_breaker(client, core)
    breaker_clock.advance(_RESET_TIMEOUT)

    in_flight = asyncio.Event()

    async def never_answers(*args: object, **kwargs: object) -> None:
        in_flight.set()
        await asyncio.Event().wait()

    with monkeypatch.context() as patch:
        patch.setattr(client, "_single_request", never_answers)
        probe = asyncio.create_task(client.health())
        await in_flight.wait()

        # While the probe is out, everyone else is refused.
        with pytest.raises(MnemoUnavailableError, match=r"state: half-open"):
            await client.health()

        probe.cancel()
        with pytest.raises(asyncio.CancelledError):
            await probe

    # Open with a fresh timestamp: had the old one been kept, 30s would already
    # have passed and this call would have gone out as a new probe.
    with pytest.raises(MnemoUnavailableError, match=r"state: open"):
        await client.health()
    assert len(core.requests) == 5

    breaker_clock.advance(_RESET_TIMEOUT)
    result = await client.health()

    assert result.status == "ok"
    assert len(core.requests) == 6


async def test_half_open_probe_answered_with_a_server_error_reopens_the_breaker(
    client: AsyncMnemoClient, core: MockCore, breaker_clock: _BreakerClock
) -> None:
    """A probe that gets a 5xx opens the breaker again, for another 30s.

    Green before the fix as well as after: a regression pin for the behaviour
    the fix must keep.
    """
    await _open_the_breaker(client, core)
    breaker_clock.advance(_RESET_TIMEOUT)
    core.respond(
        path="/api/v1/health",
        status=503,
        json={"code": "UNAVAILABLE", "message": "still down", "retryable": True},
    )

    with pytest.raises(MnemoError) as exc_info:
        await client.health()
    assert exc_info.value.status == 503

    with pytest.raises(MnemoUnavailableError, match=r"state: open"):
        await client.health()
    assert len(core.requests) == 6


async def test_half_open_probe_that_cannot_connect_reopens_the_breaker(
    breaker_clock: _BreakerClock,
) -> None:
    """The transport side of the same pin: a refused connection counts too.

    Green before the fix as well as after. Nothing listens on the port, so
    every connection is refused at once and no stand-in server is needed.
    """
    with socket.socket() as placeholder:
        placeholder.bind(("127.0.0.1", 0))
        port = placeholder.getsockname()[1]
    unreachable = AsyncMnemoClient(
        api_key="mk_test_abc123",
        base_url=f"http://127.0.0.1:{port}",
        max_retries=0,
    )

    try:
        for _ in range(5):
            with pytest.raises(MnemoUnavailableError, match="Connection error"):
                await unreachable.health()

        breaker_clock.advance(_RESET_TIMEOUT)
        with pytest.raises(MnemoUnavailableError, match="Connection error"):
            await unreachable.health()

        with pytest.raises(MnemoUnavailableError, match=r"Circuit breaker open \(state: open\)"):
            await unreachable.health()
    finally:
        await unreachable.close()


async def test_half_open_probe_success_closes_the_breaker(
    client: AsyncMnemoClient, core: MockCore, breaker_clock: _BreakerClock
) -> None:
    """A probe that succeeds closes the breaker. Green before the fix as well."""
    await _open_the_breaker(client, core)
    breaker_clock.advance(_RESET_TIMEOUT)

    assert (await client.health()).status == "ok"
    assert (await client.health()).status == "ok"
    assert len(core.requests) == 7


async def test_recent_returns_the_feed_and_its_cursor(
    client: AsyncMnemoClient, core: MockCore
) -> None:
    """The queryless feed: complete by construction, paged by cursor."""
    core.respond(
        path="/api/v1/memory/recent",
        json={
            "items": [
                {
                    "atom_id": ATOM_ID,
                    "content": "deployed the feed",
                    "domain": "work",
                    "created_at": "2026-08-06T10:00:00Z",
                    "concepts": ["deploy"],
                    "provenance": {"principal": "alice", "is_external": False},
                },
                {
                    "atom_id": "550e8400-e29b-41d4-a716-446655440001",
                    "content": "an older note with no author",
                    "domain": "work",
                    "created_at": "2026-08-05T10:00:00Z",
                },
            ],
            "next_cursor": "b3BhcXVl",
        },
    )

    r = await client.recent(limit=2)

    assert [i.content for i in r.items] == ["deployed the feed", "an older note with no author"]
    assert r.next_cursor == "b3BhcXVl"
    # Provenance is optional per item — an entry written before authorship was
    # recorded must parse, not raise.
    assert r.items[0].provenance is not None
    assert r.items[0].provenance.principal == "alice"
    assert r.items[1].provenance is None
    assert r.items[0].created_at.year == 2026


async def test_recent_sends_only_the_filters_it_was_given(
    client: AsyncMnemoClient, core: MockCore
) -> None:
    """Absent filters must be absent from the body, not sent as nulls — the
    server treats a present-but-null differently from omitted in some places,
    and sending noise makes request logs harder to read."""
    from datetime import datetime, timezone

    core.respond(path="/api/v1/memory/recent", json={"items": [], "next_cursor": None})

    await client.recent(
        since=datetime(2026, 8, 1, tzinfo=timezone.utc),
        until="2026-08-06T00:00:00Z",
        exclude_author="alice",
    )

    sent = core.requests[-1].json()
    assert sent["since"] == "2026-08-01T00:00:00+00:00"
    # A string passes through untouched: callers echo watermarks the server gave
    # them, and forcing them to parse first would be gratuitous.
    assert sent["until"] == "2026-08-06T00:00:00Z"
    assert sent["exclude_author"] == "alice"
    assert "domain" not in sent
    assert "cursor" not in sent


_GRAPH_EXAMPLE_RESPONSE = {
    "nodes": [
        {"concept": "rotation", "degree": 1},
        {"concept": "symmetry", "degree": 1},
    ],
    "edges": [
        {
            "source": "rotation",
            "target": "symmetry",
            "weight": 0.8,
            "valence": 0.1,
            "count": 3,
            "updated_at": "2026-09-24T00:00:00Z",
        }
    ],
    "truncated": False,
    "min_weight_applied": 0.0,
}


@pytest.mark.parametrize("use_async", [True, False])
async def test_graph_parses_the_response(use_async: bool, core: MockCore) -> None:
    """The example response from GraphResponseSchema, parsed through both
    clients into GraphResponse/GraphNode/GraphEdge."""
    core.respond(path="/api/v1/memory/graph", json=_GRAPH_EXAMPLE_RESPONSE)

    if use_async:
        async_client = AsyncMnemoClient(base_url=core.url, api_key="mk_test", max_retries=0)
        try:
            result = await async_client.graph(["rotation", "symmetry"])
        finally:
            await async_client.close()
    else:
        with MnemoClient(base_url=core.url, api_key="mk_test", max_retries=0) as sync_client:
            result = sync_client.graph(["rotation", "symmetry"])

    assert [n.concept for n in result.nodes] == ["rotation", "symmetry"]
    assert result.nodes[0].degree == 1
    assert len(result.edges) == 1
    edge = result.edges[0]
    assert edge.source == "rotation"
    assert edge.target == "symmetry"
    assert edge.weight == 0.8
    assert edge.valence == 0.1
    assert edge.count == 3
    assert edge.updated_at.year == 2026
    assert result.truncated is False
    assert result.min_weight_applied == 0.0


@pytest.mark.parametrize("use_async", [True, False])
async def test_graph_sends_seeds_with_the_defaults(use_async: bool, core: MockCore) -> None:
    """depth and limit carry defaults (like recent()'s limit), so they are
    always on the wire; domain and min_weight are omitted when not given."""
    core.respond(path="/api/v1/memory/graph", json=_GRAPH_EXAMPLE_RESPONSE)

    if use_async:
        async_client = AsyncMnemoClient(base_url=core.url, api_key="mk_test", max_retries=0)
        try:
            await async_client.graph(["rotation", "symmetry"])
        finally:
            await async_client.close()
    else:
        with MnemoClient(base_url=core.url, api_key="mk_test", max_retries=0) as sync_client:
            sync_client.graph(["rotation", "symmetry"])

    sent = core.requests[-1].json()
    assert sent == {
        "seeds": ["rotation", "symmetry"],
        "depth": 1,
        "limit": 100,
    }
    assert "domain" not in sent
    assert "min_weight" not in sent


async def test_graph_sends_all_fields_when_given(client: AsyncMnemoClient, core: MockCore) -> None:
    """domain and an explicit min_weight (including 0.0) must reach the wire —
    0.0 is a meaningful floor, not an absent one, per the contract."""
    core.respond(path="/api/v1/memory/graph", json=_GRAPH_EXAMPLE_RESPONSE)

    await client.graph(
        ["rotation"],
        depth=2,
        domain="xroom:room_01ABC",
        min_weight=0.0,
        limit=50,
    )

    sent = core.requests[-1].json()
    assert sent == {
        "seeds": ["rotation"],
        "depth": 2,
        "limit": 50,
        "domain": "xroom:room_01ABC",
        "min_weight": 0.0,
    }


async def test_graph_all_unknown_seeds_is_an_empty_graph_not_an_error(
    client: AsyncMnemoClient, core: MockCore
) -> None:
    """An unknown seed contributes nothing: a 200 empty graph, not a 404 —
    same "absence is not an error" contract as /memory/recent."""
    core.respond(
        path="/api/v1/memory/graph",
        json={"nodes": [], "edges": [], "truncated": False, "min_weight_applied": 0.0},
    )

    result = await client.graph(["no-such-concept"])

    assert result.nodes == []
    assert result.edges == []
    assert result.truncated is False


async def test_read_forwards_the_temporal_params(
    client: AsyncMnemoClient, core: MockCore
) -> None:
    """These shipped in the API in August and the SDK had never learned them, so
    a Python caller could not use half of what /memory/read offers."""
    core.respond(
        path="/api/v1/memory/read",
        json={
            "items": [],
            "episodic_hit": False,
            "query_concepts": [],
            "expanded_concepts": [],
            "search_time_ms": 1.0,
        },
    )

    await client.read(
        "anything",
        since="2026-08-01T00:00:00Z",
        until="2026-08-06T00:00:00Z",
        order_by="recency",
        exclude_author="bob",
    )

    sent = core.requests[-1].json()
    assert sent["since"] == "2026-08-01T00:00:00Z"
    assert sent["until"] == "2026-08-06T00:00:00Z"
    assert sent["order_by"] == "recency"
    assert sent["exclude_author"] == "bob"


async def test_read_items_keep_created_at_and_provenance(
    client: AsyncMnemoClient, core: MockCore
) -> None:
    """The SDK was parsing read responses without these two fields, so a caller
    saw a memory with no timestamp and no author even when the API sent both."""
    core.respond(
        path="/api/v1/memory/read",
        json={
            "items": [
                {
                    "atom_id": ATOM_ID,
                    "content": "x",
                    "relevance": 0.9,
                    "similarity": 0.9,
                    "valence": 0.0,
                    "importance": 0.5,
                    "source": "semantic",
                    "concepts": [],
                    "domain": "general",
                    "created_at": "2026-08-06T10:00:00Z",
                    "provenance": {"principal": "alice"},
                }
            ],
            "episodic_hit": False,
            "query_concepts": [],
            "expanded_concepts": [],
            "search_time_ms": 1.0,
        },
    )

    r = await client.read("x")

    assert r.items[0].created_at is not None
    assert r.items[0].provenance is not None
    assert r.items[0].provenance.principal == "alice"


async def test_read_still_parses_a_response_without_the_new_fields(
    client: AsyncMnemoClient, core: MockCore
) -> None:
    """Compatibility pin: an older core, or a cached response, omits both — that
    must stay a parse, not an exception."""
    core.respond(
        path="/api/v1/memory/read",
        json={
            "items": [
                {
                    "atom_id": ATOM_ID,
                    "content": "x",
                    "relevance": 0.9,
                    "similarity": 0.9,
                    "valence": 0.0,
                    "importance": 0.5,
                    "source": "semantic",
                    "concepts": [],
                    "domain": "general",
                }
            ],
            "episodic_hit": False,
            "query_concepts": [],
            "expanded_concepts": [],
            "search_time_ms": 1.0,
        },
    )

    r = await client.read("x")

    assert r.items[0].created_at is None
    assert r.items[0].provenance is None


async def test_validation_error_names_the_field_and_the_limit(
    client: AsyncMnemoClient, core: MockCore
) -> None:
    """Expose the actionable validation detail instead of only its summary."""
    core.respond(
        path="/api/v1/memory/write",
        status=400,
        json={
            "code": "VALIDATION_ERROR",
            "message": "Request validation failed",
            "requestId": "01KX77H1AX5E2457MDWRP1H72V",
            "retryable": False,
            "details": {
                "errors": [
                    {
                        "loc": ["body", "content"],
                        "msg": "String should have at most 10000 characters",
                        "type": "string_too_long",
                    }
                ]
            },
        },
    )

    with pytest.raises(MnemoError) as exc_info:
        await client.write("x" * 10_001)

    assert str(exc_info.value) == (
        "Request validation failed "
        "(content: String should have at most 10000 characters)"
    )
    assert exc_info.value.retryable is False


async def test_validation_error_reports_every_field_that_failed(
    client: AsyncMnemoClient, core: MockCore
) -> None:
    """One response can carry several independent, actionable failures."""
    core.respond(
        path="/api/v1/memory/write",
        status=400,
        json={
            "code": "VALIDATION_ERROR",
            "message": "Request validation failed",
            "retryable": False,
            "details": {
                "errors": [
                    {
                        "loc": ["body", "content"],
                        "msg": "String should have at most 10000 characters",
                        "type": "string_too_long",
                    },
                    {
                        "loc": ["body", "domain"],
                        "msg": "String should have at most 100 characters",
                        "type": "string_too_long",
                    },
                ]
            },
        },
    )

    with pytest.raises(MnemoError) as exc_info:
        await client.write("x" * 10_001, domain="d" * 101)

    assert str(exc_info.value) == (
        "Request validation failed "
        "(content: String should have at most 10000 characters; "
        "domain: String should have at most 100 characters)"
    )


async def test_enriched_validation_summary_is_not_duplicated(
    client: AsyncMnemoClient, core: MockCore
) -> None:
    """Newer Core versions may already copy the first detail into ``message``."""
    summary = (
        "Request validation failed: body.content: "
        "String should have at most 10000 characters"
    )
    core.respond(
        path="/api/v1/memory/write",
        status=400,
        json={
            "message": summary,
            "retryable": False,
            "details": {
                "errors": [
                    {
                        "loc": ["body", "content"],
                        "msg": "String should have at most 10000 characters",
                    }
                ]
            },
        },
    )

    with pytest.raises(MnemoError) as exc_info:
        await client.write("x" * 10_001)

    assert str(exc_info.value) == summary


# --- 0.4.0: the revision chain and the episodic fingerprint, on the wire ---

_READ_EMPTY = {
    "items": [],
    "episodic_hit": False,
    "query_concepts": [],
    "expanded_concepts": [],
    "search_time_ms": 1.0,
}


@pytest.mark.parametrize("use_async", [True, False])
async def test_read_sends_diversity_when_above_zero(use_async: bool, core: MockCore) -> None:
    """core#656 accepts ``diversity`` on POST /memory/read; both clients must
    put it on the wire when the caller asks for it."""
    core.respond(path="/api/v1/memory/read", json=_READ_EMPTY)

    if use_async:
        async_client = AsyncMnemoClient(base_url=core.url, api_key="mk_test", max_retries=0)
        try:
            await async_client.read("x", diversity=0.3)
        finally:
            await async_client.close()
    else:
        with MnemoClient(base_url=core.url, api_key="mk_test", max_retries=0) as sync_client:
            sync_client.read("x", diversity=0.3)

    assert core.requests[-1].json()["diversity"] == 0.3


@pytest.mark.parametrize(
    ("given", "sent"), [({"domain": ""}, {"domain": ""}), ({"domain": None}, {}), ({}, {})]
)
async def test_an_empty_domain_is_sent_and_a_missing_one_is_left_out(
    given: dict[str, Any], sent: dict[str, Any], client: AsyncMnemoClient, core: MockCore
) -> None:
    """Left out, the call covers every domain of the account. An empty one names a
    domain that holds nothing, so dropping it would answer another question."""
    core.respond(path="/api/v1/memory/read", json=_READ_EMPTY)
    core.respond(path="/api/v1/memory/recent", json={"items": [], "next_cursor": None})

    await client.read("x", **given)
    await client.recent(**given)

    for request in core.requests[-2:]:
        assert {k: v for k, v in request.json().items() if k == "domain"} == sent


async def test_read_omits_diversity_at_zero(client: AsyncMnemoClient, core: MockCore) -> None:
    """0 is the engine's own default, so the body stays byte-identical to what
    an older core accepts."""
    core.respond(path="/api/v1/memory/read", json=_READ_EMPTY)

    await client.read("x", diversity=0.0)

    assert "diversity" not in core.requests[-1].json()


@pytest.mark.parametrize("use_async", [True, False])
async def test_read_sends_include_history_and_fingerprint_when_given(
    use_async: bool, core: MockCore
) -> None:
    """The API has accepted both since the revision chain shipped; a Python
    caller could reach neither. Both clients must put them on the wire."""
    core.respond(path="/api/v1/memory/read", json=_READ_EMPTY)

    if use_async:
        async_client = AsyncMnemoClient(base_url=core.url, api_key="mk_test", max_retries=0)
        try:
            await async_client.read("x", include_history=True, fingerprint="task:abc")
        finally:
            await async_client.close()
    else:
        with MnemoClient(base_url=core.url, api_key="mk_test", max_retries=0) as sync_client:
            sync_client.read("x", include_history=True, fingerprint="task:abc")

    sent = core.requests[-1].json()
    assert sent["include_history"] is True
    assert sent["fingerprint"] == "task:abc"


async def test_read_omits_include_history_and_fingerprint_by_default(
    client: AsyncMnemoClient, core: MockCore
) -> None:
    """A request from a caller that asked for neither must be byte-identical to
    before 0.4.0: the server ignores unknown read fields rather than rejecting
    them, so an older core would not complain, but the body must not grow."""
    core.respond(path="/api/v1/memory/read", json=_READ_EMPTY)

    await client.read("x")

    sent = core.requests[-1].json()
    assert "include_history" not in sent
    assert "fingerprint" not in sent


@pytest.mark.parametrize("use_async", [True, False])
async def test_recent_sends_include_history_only_when_true(
    use_async: bool, core: MockCore
) -> None:
    core.respond(path="/api/v1/memory/recent", json={"items": [], "next_cursor": None})

    if use_async:
        async_client = AsyncMnemoClient(base_url=core.url, api_key="mk_test", max_retries=0)
        try:
            await async_client.recent(include_history=True)
            await async_client.recent()
        finally:
            await async_client.close()
    else:
        with MnemoClient(base_url=core.url, api_key="mk_test", max_retries=0) as sync_client:
            sync_client.recent(include_history=True)
            sync_client.recent()

    assert core.requests[-2].json()["include_history"] is True
    assert "include_history" not in core.requests[-1].json()


@pytest.mark.parametrize("use_async", [True, False])
async def test_write_sends_fingerprint_when_given_and_omits_it_otherwise(
    use_async: bool, core: MockCore
) -> None:
    core.respond(
        path="/api/v1/memory/write",
        json={"stored": True, "atom_id": ATOM_ID, "importance": 0.5, "reason": "novel insight"},
    )

    if use_async:
        async_client = AsyncMnemoClient(base_url=core.url, api_key="mk_test", max_retries=0)
        try:
            await async_client.write("m", fingerprint="task:abc")
            await async_client.write("m")
        finally:
            await async_client.close()
    else:
        with MnemoClient(base_url=core.url, api_key="mk_test", max_retries=0) as sync_client:
            sync_client.write("m", fingerprint="task:abc")
            sync_client.write("m")

    assert core.requests[-2].json()["fingerprint"] == "task:abc"
    assert "fingerprint" not in core.requests[-1].json()


_HISTORY_ITEM = {
    "atom_id": "550e8400-e29b-41d4-a716-446655440001",
    "content": "old",
    "relevance": 0.8,
    "similarity": 0.8,
    "valence": 0.0,
    "importance": 0.5,
    "source": "semantic",
    "concepts": [],
    "domain": "general",
    "superseded_by": "550e8400-e29b-41d4-a716-446655440002",
}
_TIP_ITEM = {
    "atom_id": "550e8400-e29b-41d4-a716-446655440002",
    "content": "new",
    "relevance": 0.9,
    "similarity": 0.9,
    "valence": 0.0,
    "importance": 0.5,
    "source": "semantic",
    "concepts": [],
    "domain": "general",
    "supersedes": ["550e8400-e29b-41d4-a716-446655440001"],
}


async def test_read_items_carry_the_revision_chain(
    client: AsyncMnemoClient, core: MockCore
) -> None:
    """`supersedes` and `superseded_by` are omitted on the wire when they do not
    apply, so an item that replaced nothing parses with an empty list and the
    live tip parses with `superseded_by` None; a present `superseded_by` is
    what marks an item as history."""
    core.respond(
        path="/api/v1/memory/read",
        json={**_READ_EMPTY, "items": [_TIP_ITEM, _HISTORY_ITEM]},
    )

    result = await client.read("x", include_history=True)

    tip, old = result.items
    assert tip.superseded_by is None
    assert [str(i) for i in tip.supersedes] == ["550e8400-e29b-41d4-a716-446655440001"]
    assert str(old.superseded_by) == "550e8400-e29b-41d4-a716-446655440002"
    assert old.supersedes == []


async def test_recent_items_carry_the_revision_chain(
    client: AsyncMnemoClient, core: MockCore
) -> None:
    core.respond(
        path="/api/v1/memory/recent",
        json={
            "items": [
                {
                    "atom_id": "550e8400-e29b-41d4-a716-446655440001",
                    "content": "old",
                    "domain": "general",
                    "created_at": "2026-09-01T00:00:00Z",
                    "superseded_by": "550e8400-e29b-41d4-a716-446655440002",
                },
                {
                    "atom_id": "550e8400-e29b-41d4-a716-446655440002",
                    "content": "new",
                    "domain": "general",
                    "created_at": "2026-09-02T00:00:00Z",
                },
            ],
            "next_cursor": None,
        },
    )

    result = await client.recent(include_history=True)

    old, tip = result.items
    assert str(old.superseded_by) == "550e8400-e29b-41d4-a716-446655440002"
    assert tip.superseded_by is None and tip.supersedes == []


# --- 0.7.0: event dates, exact duplicates, the history of one memory --------
#
# Paths, field names and answers follow the API's published schema,
# https://core.mnemoverse.com/openapi.json, as served on 2026-12-24.

_V1 = "550e8400-e29b-41d4-a716-446655440001"
_V2 = "550e8400-e29b-41d4-a716-446655440002"
_GONE = "550e8400-e29b-41d4-a716-446655440003"


async def _call(use_async: bool, core: MockCore, method: str, *args: Any, **kwargs: Any) -> Any:
    """One call through either client. Both must put the same request on the wire."""
    if use_async:
        async with AsyncMnemoClient(
            base_url=core.url, api_key="mk_test", max_retries=0
        ) as async_client:
            return await getattr(async_client, method)(*args, **kwargs)
    with MnemoClient(base_url=core.url, api_key="mk_test", max_retries=0) as sync_client:
        return getattr(sync_client, method)(*args, **kwargs)


@pytest.mark.parametrize("use_async", [True, False])
@pytest.mark.parametrize(
    ("occurred_at", "on_the_wire"),
    [
        pytest.param(date(2026, 11, 4), "2026-11-04", id="date"),
        pytest.param(
            datetime(2026, 11, 4, 15, 30, tzinfo=timezone(timedelta(hours=3))),
            "2026-11-04T15:30:00+03:00",
            id="aware datetime",
        ),
        # The service reads a time without an offset as UTC. The client sends
        # it as it is and does not write an offset in for the caller.
        pytest.param(datetime(2026, 11, 4, 15, 30), "2026-11-04T15:30:00", id="naive datetime"),
        pytest.param("2026-11-04", "2026-11-04", id="date string"),
        pytest.param("2026-11-04T15:30:00Z", "2026-11-04T15:30:00Z", id="instant string"),
    ],
)
async def test_write_sends_the_event_date(
    occurred_at: Any, on_the_wire: str, use_async: bool, core: MockCore
) -> None:
    await _call(use_async, core, "write", "met Ada", occurred_at=occurred_at)

    assert core.requests[-1].json().get("occurred_at") == on_the_wire


@pytest.mark.parametrize("use_async", [True, False])
async def test_write_batch_sends_the_event_date_of_each_item(
    use_async: bool, core: MockCore
) -> None:
    """An item takes the same values as ``write()``, and JSON has no date type:
    a ``datetime`` forwarded as it is would fail before it reached the wire.
    The dicts belong to the caller and stay as they were."""
    items = [
        {"content": "a", "occurred_at": datetime(2026, 11, 4, 15, 30, tzinfo=timezone.utc)},
        {"content": "b", "occurred_at": date(2026, 11, 5)},
        {"content": "c", "occurred_at": "2026-11-06"},
        {"content": "d", "occurred_at": None},
        {"content": "e"},
    ]
    as_given = [dict(item) for item in items]

    await _call(use_async, core, "write_batch", items)

    assert core.requests[-1].json() == {
        "items": [
            {"content": "a", "occurred_at": "2026-11-04T15:30:00+00:00"},
            {"content": "b", "occurred_at": "2026-11-05"},
            {"content": "c", "occurred_at": "2026-11-06"},
            {"content": "d", "occurred_at": None},
            {"content": "e"},
        ]
    }
    assert items == as_given


@pytest.mark.parametrize("use_async", [True, False])
@pytest.mark.parametrize(
    "occurred_at",
    ["2026", "20261104", "2026-11", "4 November 2026", "", 2026, 1762268400.0],
    ids=repr,
)
async def test_an_event_date_that_is_not_a_full_date_never_leaves_the_client(
    occurred_at: Any, use_async: bool, core: MockCore
) -> None:
    """The service reads a bare number as Unix seconds: "2026" and "20261104"
    would be stored as moments in 1970, and a stored event date cannot be
    changed. In a batch the error says which item it is."""
    with pytest.raises(ValueError, match=r"^occurred_at must be "):
        await _call(use_async, core, "write", "met Ada", occurred_at=occurred_at)
    with pytest.raises(ValueError, match=r"^items\.1\.occurred_at must be "):
        await _call(
            use_async,
            core,
            "write_batch",
            [{"content": "a"}, {"content": "b", "occurred_at": occurred_at}],
        )

    assert core.requests == []


_NEXT_DECADE = date(2030, 1, 1)


@pytest.mark.parametrize("use_async", [True, False])
@pytest.mark.parametrize(
    ("method", "args", "kwargs", "path", "loc"),
    [
        pytest.param(
            "write",
            ("a plan",),
            {"occurred_at": _NEXT_DECADE},
            "write",
            ["body", "occurred_at"],
            id="write",
        ),
        pytest.param(
            "write_batch",
            ([{"content": "a plan", "occurred_at": _NEXT_DECADE}],),
            {},
            "write-batch",
            ["body", "items", 0, "occurred_at"],
            id="write_batch",
        ),
    ],
)
async def test_an_event_date_the_service_refuses_is_an_error_that_says_why(
    method: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    path: str,
    loc: list[Any],
    use_async: bool,
    core: MockCore,
) -> None:
    """A date in the future or before 1970 is the service's to refuse: it has
    the clock. The caller gets the field and the reason, and no retry."""
    reason = (
        "Value error, occurred_at may not be in the future (more than 5 minutes "
        "ahead of the server clock); got 2030-01-01T00:00:00+00:00"
    )
    core.respond(
        path=f"/api/v1/memory/{path}",
        status=400,
        json={
            "code": "VALIDATION_ERROR",
            "message": "Request validation failed",
            "requestId": "req_1",
            "retryable": False,
            "details": {"errors": [{"loc": loc, "msg": reason, "type": "value_error"}]},
        },
    )

    with pytest.raises(MnemoError) as exc_info:
        await _call(use_async, core, method, *args, **kwargs)

    field = ".".join(str(part) for part in loc[1:])
    assert str(exc_info.value) == f"Request validation failed ({field}: {reason})"
    assert exc_info.value.status == 400
    assert exc_info.value.retryable is False


# The service leaves ``occurred_at`` out of an entry whose write gave none, and
# a service from before the field never sends it.
_ENTRY_EVENT_DATES = [
    pytest.param(
        {"occurred_at": "2026-11-04T12:30:00Z"},
        datetime(2026, 11, 4, 12, 30, tzinfo=timezone.utc),
        id="with",
    ),
    pytest.param({}, None, id="without"),
]


@pytest.mark.parametrize(("sent", "expected"), _ENTRY_EVENT_DATES)
async def test_read_items_carry_the_event_date(
    sent: dict[str, Any], expected: datetime | None, client: AsyncMnemoClient, core: MockCore
) -> None:
    core.respond(
        path="/api/v1/memory/read", json={**_READ_EMPTY, "items": [{**_TIP_ITEM, **sent}]}
    )

    result = await client.read("x")

    assert result.items[0].occurred_at == expected


@pytest.mark.parametrize(("sent", "expected"), _ENTRY_EVENT_DATES)
async def test_recent_items_carry_the_event_date(
    sent: dict[str, Any], expected: datetime | None, client: AsyncMnemoClient, core: MockCore
) -> None:
    entry = {
        "atom_id": ATOM_ID,
        "content": "met Ada",
        "domain": "general",
        "created_at": "2026-12-24T09:15:00Z",
        **sent,
    }
    core.respond(path="/api/v1/memory/recent", json={"items": [entry], "next_cursor": None})

    result = await client.recent()

    assert result.items[0].occurred_at == expected
    assert result.items[0].created_at == datetime(2026, 12, 24, 9, 15, tzinfo=timezone.utc)


async def test_write_parses_an_answer_without_duplicate_of(
    client: AsyncMnemoClient, core: MockCore
) -> None:
    """A service from before the field. The answers that carry it are in
    ``test_write_not_stored_is_a_result_not_an_error``."""
    core.respond(path="/api/v1/memory/write", json={"stored": True, "atom_id": ATOM_ID})

    result = await client.write("met Ada")

    assert result.stored is True
    assert result.duplicate_of is None


@pytest.mark.parametrize("use_async", [True, False])
async def test_write_batch_says_which_item_is_a_duplicate_and_of_what(
    use_async: bool, core: MockCore
) -> None:
    """A refused item is not a failed one: ``error`` stays empty, so without
    ``reason`` and ``duplicate_of`` the caller could not tell why it was not
    stored."""
    core.respond(
        path="/api/v1/memory/write-batch",
        json={
            "total_count": 2,
            "stored_count": 1,
            "results": [
                {
                    "index": 0,
                    "stored": True,
                    "atom_id": ATOM_ID,
                    "importance": 1.0,
                    "reason": "",
                    "error": None,
                    "duplicate_of": None,
                },
                {
                    "index": 1,
                    "stored": False,
                    "atom_id": None,
                    "importance": 1.0,
                    "reason": "exact_duplicate",
                    "error": None,
                    "duplicate_of": _V1,
                },
            ],
        },
    )

    result = await _call(
        use_async, core, "write_batch", [{"content": "new"}, {"content": "said before"}]
    )

    stored, refused = result.results
    assert (stored.reason, stored.duplicate_of) == ("", None)
    assert (refused.reason, refused.duplicate_of) == ("exact_duplicate", UUID(_V1))
    assert refused.error is None


async def test_write_batch_parses_results_without_reason_and_duplicate_of(
    client: AsyncMnemoClient, core: MockCore
) -> None:
    """The answer of a service from before the two fields."""
    core.respond(
        path="/api/v1/memory/write-batch",
        json={
            "total_count": 1,
            "stored_count": 0,
            "results": [{"index": 0, "stored": False, "error": None}],
        },
    )

    result = await client.write_batch([{"content": "said before"}])

    assert result.results[0].reason == ""
    assert result.results[0].duplicate_of is None


_HISTORY = {
    "atom_id": _V1,
    "revisions": [
        {
            "id": _V1,
            "content": "The office is in Lyon.",
            "domain": "work",
            "concepts": ["office"],
            "created_at": "2026-10-01T09:00:00Z",
            "superseded_by": _V2,
            "is_head": False,
        },
        {
            "id": _V2,
            "content": "The office is in Paris.",
            "domain": "work",
            "concepts": ["office", "paris"],
            "created_at": "2026-12-01T09:00:00Z",
            "supersedes": [_V1],
            "is_head": True,
        },
    ],
    "dangling": [],
    "truncated": False,
}


@pytest.mark.parametrize("use_async", [True, False])
@pytest.mark.parametrize("atom_id", [_V1, UUID(_V1)], ids=["str", "UUID"])
async def test_history_lists_every_revision_of_one_memory(
    atom_id: UUID | str, use_async: bool, core: MockCore
) -> None:
    core.respond(path=f"/api/v1/memory/atoms/{_V1}/chain", json=_HISTORY)

    result = await _call(use_async, core, "history", atom_id)

    assert core.requests[-1].method == "GET"
    assert core.requests[-1].content == b""
    assert isinstance(result, HistoryResponse)
    # Every field of the answer is kept, so it reads back as it was sent. The
    # links the service left out are there, and empty.
    old, current = _HISTORY["revisions"]
    assert result.model_dump(mode="json") == {
        **_HISTORY,
        "revisions": [{**old, "supersedes": []}, {**current, "superseded_by": None}],
    }
    assert isinstance(result.revisions[1], HistoryRevision)
    assert result.revisions[1].supersedes == [result.revisions[0].id] == [UUID(_V1)]
    assert result.revisions[1].created_at == datetime(2026, 12, 1, 9, tzinfo=timezone.utc)


async def test_history_says_what_it_could_not_return(
    client: AsyncMnemoClient, core: MockCore
) -> None:
    """The revision that replaced this one is no longer available, and the
    service stopped early. Neither is an error, so both must reach the caller:
    without them the last entry would pass for the current one."""
    old = {**_HISTORY["revisions"][0], "superseded_by": _GONE}
    core.respond(
        path=f"/api/v1/memory/atoms/{_V1}/chain",
        json={"atom_id": _V1, "revisions": [old], "dangling": [_GONE], "truncated": True},
    )

    result = await client.history(_V1)

    assert [revision.is_head for revision in result.revisions] == [False]
    assert result.dangling == [UUID(_GONE)]
    assert result.truncated is True


async def test_history_parses_an_answer_with_the_required_fields_only(
    client: AsyncMnemoClient, core: MockCore
) -> None:
    """A memory that was never replaced: the links are left out of the JSON."""
    core.respond(
        path=f"/api/v1/memory/atoms/{_V1}/chain",
        json={
            "atom_id": _V1,
            "revisions": [
                {
                    "id": _V1,
                    "content": "The office is in Lyon.",
                    "domain": "work",
                    "created_at": "2026-10-01T09:00:00Z",
                    "is_head": True,
                }
            ],
        },
    )

    result = await client.history(_V1)

    (only,) = result.revisions
    assert only.is_head is True
    assert (only.concepts, only.supersedes, only.superseded_by) == ([], [], None)
    assert (result.dangling, result.truncated) == ([], False)


@pytest.mark.parametrize("use_async", [True, False])
async def test_history_of_an_unknown_memory_is_a_404(use_async: bool, core: MockCore) -> None:
    core.respond(
        path=f"/api/v1/memory/atoms/{_GONE}/chain",
        status=404,
        json={
            "code": "NOT_FOUND",
            "message": f"Atom {_GONE} not found",
            "requestId": "req_1",
            "retryable": False,
            "details": None,
        },
    )

    with pytest.raises(MnemoError, match="not found") as exc_info:
        await _call(use_async, core, "history", _GONE)

    assert exc_info.value.status == 404


@pytest.mark.parametrize("use_async", [True, False])
@pytest.mark.parametrize(
    "atom_id", ["", "abc", "..", f"{_V1}/../../stats", f"{_V1}?x=1", None], ids=repr
)
async def test_history_takes_nothing_but_a_memory_id(
    atom_id: Any, use_async: bool, core: MockCore
) -> None:
    """The id becomes a part of the path, so anything else could ask another
    route. ``None`` is the ``atom_id`` of a write that was not stored."""
    with pytest.raises(ValueError, match="UUID"):
        await _call(use_async, core, "history", atom_id)

    assert core.requests == []


@pytest.mark.parametrize("use_async", [True, False])
@pytest.mark.parametrize(
    ("method", "args", "field", "value"),
    [
        pytest.param("recent", (), "time_basis", "added", id="recent time_basis"),
        pytest.param("recent", (), "concept", "deploy", id="recent concept"),
        pytest.param("read", ("x",), "concept", "deploy", id="read concept"),
        # The service refuses an empty concept. Dropped here, it would turn
        # into an unfiltered answer that looks like a filtered one.
        pytest.param("recent", (), "concept", "", id="recent empty concept"),
        pytest.param("read", ("x",), "concept", "", id="read empty concept"),
    ],
)
async def test_the_new_filters_reach_the_wire(
    method: str, args: tuple[Any, ...], field: str, value: str, use_async: bool, core: MockCore
) -> None:
    await _call(use_async, core, method, *args, **{field: value})

    assert core.requests[-1].json().get(field) == value


@pytest.mark.parametrize("use_async", [True, False])
@pytest.mark.parametrize(
    ("method", "args", "body"),
    [
        ("write", ("m",), {"content": "m", "domain": "general"}),
        ("write_batch", ([{"content": "m"}],), {"items": [{"content": "m"}]}),
        (
            "read",
            ("x",),
            {"query": "x", "top_k": 10, "min_relevance": 0.3, "include_associations": True},
        ),
        ("recent", (), {"limit": 20}),
    ],
    ids=["write", "write_batch", "read", "recent"],
)
async def test_a_call_that_uses_nothing_new_sends_what_0_6_0_sent(
    method: str, args: tuple[Any, ...], body: dict[str, Any], use_async: bool, core: MockCore
) -> None:
    await _call(use_async, core, method, *args)

    assert core.requests[-1].json() == body
