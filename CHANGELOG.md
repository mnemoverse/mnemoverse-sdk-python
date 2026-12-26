# Changelog

All notable changes to `mnemoverse` (PyPI).

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The
project is pre-1.0, so a MINOR bump may change behaviour.

**Versioning is per-package, not shared with the rest of Mnemoverse.**
`@mnemoverse/mcp-memory-server`, `@mnemoverse/memory-viz` and this SDK ship on
their own cadence and carry their own numbers; a shared number would force
empty releases and would claim a history a package does not have. What IS
aligned across clients is the *core contract* each one speaks — see
`mnemoverse-mcp-remote/contracts/` for the snapshot-with-source-SHA pattern
this repo should adopt next.

**What counts as a PATCH here.** A patch may change text — exception messages,
docstrings, README prose — and may fix behaviour that was plainly a defect,
provided no public name is added, removed, renamed or retyped, and no method
changes what it sends on the wire. Anything that adds a public class, method or
keyword argument is a MINOR, even pre-1.0.

## [Unreleased]

## [0.7.0] — 2026-12-24

One new method, new keyword arguments and new response fields, so a MINOR under
the rule above. A call that uses none of them sends the same request as in
0.6.0, except for one check on batch items (see Changed). An answer without the
new fields still parses.

### Added

- **`occurred_at` on `write()` and on every item of `write_batch()`:** when the
  remembered thing happened, when that is not the moment of the write. It takes
  a `datetime`, a `date`, or an ISO 8601 string that starts with a full date. A
  time without a UTC offset is sent as it is, and the service reads it as UTC; a
  date alone is 00:00 UTC of that day. Reads filter and order by this date, and
  it cannot be changed later. The service refuses a date before 1970 or more
  than 5 minutes in the future (`MnemoError`, `status` 400) and stores nothing.
  A value that does not start with a full date (`"2026"`, `"20261104"`) raises
  `ValueError` before any request, because the service would read it as Unix
  seconds and store a moment in 1970.
- **`occurred_at` on `MemoryItem` and `RecentItem`.** `None` when the write gave
  no date.
- **`history(atom_id)`:** the available revisions of one memory, oldest to
  newest, from the id of any of them (`GET /memory/atoms/{id}/chain`). A memory
  replaced with `supersedes` is kept, and this lists it even when reads hide it.
  The service reads a limited number of revisions, so a long history comes back
  as a part, with `truncated` set. `dangling` holds the ids that are no longer
  available. The current revision has `is_head`; when none has it, the answer
  does not say which one is current. New public types: `HistoryResponse` and
  `HistoryRevision`.
- **`duplicate_of` on `WriteResponse`:** the id of the memory that already has
  the same text, when the write was refused as an exact duplicate. `None` in
  every other case.
- **`reason` and `duplicate_of` on `WriteBatchItemResult`.** A refused item of a
  batch said only `stored=False`; the service sent the reason and the client
  dropped it.
- **`time_basis` on `recent()`:** the time that orders the feed and that
  `since`, `until` and `cursor` read. `"event"`, the service's default, is
  `occurred_at` when the write gave one, otherwise `created_at`. `"added"` is
  always `created_at`, the one to ask what is new since the last look. A cursor
  continues only the `time_basis` it was returned under.
- **`concept` on `read()` and `recent()`:** only the memories that carry this
  concept, matched exactly. It is a filter; `concepts` on `read()` is still a
  hint for the ranking. A cursor does not carry it, so send it with every page.

### Changed

- **`write_batch()` checks the `occurred_at` of its items.** 0.6.0 forwarded the
  items unread, so an ISO 8601 string already worked there and still does. A
  value that is not a full date now raises `ValueError` and names the item. That
  includes a Unix timestamp, which the service accepted as a number: pass
  `datetime.fromtimestamp(seconds, tz=timezone.utc)` instead.
- **`read()` and `recent()` send an empty `domain` as it is.** `domain=""` was
  left out of the request, so the call covered every domain of the account. An
  empty string names a domain that holds nothing. For the whole account leave
  `domain` out or pass `None`.
- **README and docstrings: `since` and `until` read the event date.** They said
  "creation time", which is true only for a memory without `occurred_at`. The
  example that catches up on a shared room now passes `time_basis="added"`, and
  `since` again with the second page: a cursor carries none of the filters.

## [0.6.0] — 2026-12-17

New attributes on `MnemoRateLimitError` and new keyword arguments on its
constructor, so a MINOR under the rule above. For existing code two things
change, both only for the daily-limit 429 and both listed under Changed: the
text of the message, and no retry when the body carries no `retryable`. No
request changes on the wire.

### Added

- **`MnemoRateLimitError` tells the daily limit apart and says when it
  resets.** Three refusals share status 429: the per-minute rate limit, the
  daily limit, and the stored-memory limit (or a plan state that blocks
  writes). The daily one could be recognised only by `retryable is False`,
  which the stored-memory refusal shares, and its `retry_after` is the time
  to the next 00:00 UTC, so a caller that slept on it could sleep for up to
  24 hours. New on the exception, from both clients:
  - `is_daily_limit` (a property): `True` only for the daily limit.
  - `reset_at`: when the daily limit resets, a timezone-aware UTC
    `datetime`. Read from `details.reset_at` in the error body and, when
    that is absent or unreadable, from the `X-DailyLimit-Reset` header.
  - `daily_limit` and `daily_used`: the day's allowance and how much of it
    is spent.

  For the other two kinds of 429, and for a server that sends none of this,
  they are `False` and `None`. `reset_at`, `daily_limit` and `daily_used`
  are also optional keyword-only arguments of the constructor; `message`,
  `retry_after` and `retryable` keep their position and meaning.
- **README: a "Limits" section** on the three kinds of 429 and what to do
  about each: wait `retry_after` for the per-minute limit, do not wait for
  the daily one, upgrade for the stored-memory one.

### Changed

- **The message of a daily-limit 429 says when the limit resets.** It was
  the API's own text, which named no time, and is now written by the SDK:
  - before: `Daily limit reached (1000/1000). Upgrade at https://console.mnemoverse.com/dashboard/usage`
  - now: `Daily limit used up (1000/1000). It resets at 00:00 UTC on 2026-12-18. Upgrade to continue now: https://console.mnemoverse.com/dashboard/usage`

  Code that matched on the old text should check `is_daily_limit` instead.
  The messages of the other 429s are unchanged.

- **A daily-limit 429 is never retried.** It already was not when the API said
  `retryable: false`. A response recognised only by its reset header, with no
  `retryable` in the body, was retried up to three times; it is now raised
  after one request too. No backoff delay is longer than two seconds whatever
  `Retry-After` says, as before and now pinned by tests.

- **The source distribution no longer includes a development copy of the API
  schema.** Nothing in the package read the file and it was never part of
  the wheel, so `pip install mnemoverse` installs the same files as before.
  The sdist is now an explicit list in `pyproject.toml`
  (`[tool.hatch.build.targets.sdist]`): the `mnemoverse` package, `tests/`,
  `README.md`, `LICENSE`, `CHANGELOG.md` and `pyproject.toml`. The CI
  workflow files and `.gitattributes` are no longer in it either. A test
  builds the sdist and fails if it contains any other file; the `dev` extra
  gains `hatchling`, which that test builds with.

## [0.5.2] — 2026-11-13

Defect fixes only: no public name, signature or request body changes, so a
PATCH under the rule above.

### Fixed

- **The circuit breaker no longer gets stuck half-open.** After 30 seconds
  open, the breaker lets one call through as a probe and refuses every other
  call until the probe reports back. The probe reported back only when it
  succeeded or failed in a way that counts against the service (a 5xx, a
  timeout, a refused connection). A probe answered with a caller error (401,
  403, 404, 422, a quota 429), cancelled (`asyncio.CancelledError`, from
  `asyncio.wait_for` or a task group shutting down), or failing with an
  exception that is not an HTTP answer reported nothing. From then on every
  call on that client raised
  `MnemoUnavailableError: Circuit breaker open (state: half-open)` without
  reaching the network, even with the service up, until the process
  restarted. A probe that gets an answer from the service now closes the
  breaker, and the caller still gets the error. A probe that ends with no
  answer puts the breaker back to open for another 30 seconds, without
  counting as a failure. Nothing changes while the breaker is closed. Fixed
  for both clients: `MnemoClient` runs on `AsyncMnemoClient`'s breaker.
- **A 403 reports `status == 403`.** It is still raised as `MnemoAuthError`,
  but carried `status == 401`, so a key without access could not be told
  apart from a missing or invalid key. A 401 is unchanged.

## [0.5.1] — 2026-11-13

Package metadata and README text only. No public name, signature or request
changes, so this ships as a PATCH under the rule above.

### Changed

- **The PyPI summary and the top of the README** describe the package by
  what it does: write, read and rate recalled memories. The opening now shows
  the two basic calls, `domain="user:<id>"` for keeping each user's memories
  apart, and the Free plan numbers from
  [mnemoverse.com/pricing](https://mnemoverse.com/pricing). It and the Quick
  Start feedback comment say that rating a recalled memory as helpful or
  misleading re-ranks what comes back next.
- **No em dashes** in the summary or the README (nine lines).
- **Shared rooms are no longer described as beta** in the README (owner
  decision of 2026-11-10). (#25)

## [0.5.0] — 2026-10-06

### Added

- **`diversity` on `read()`** (0 to 1, default 0), sync and async, passed to
  core's `POST /memory/read` (core#656). Above 0, a match that is a near-copy
  of one already picked gives its slot to the next distinct memory (maximal
  marginal relevance); it changes which memories come back, not their scores,
  and applies only when there are more matches than `top_k` and `top_k` is
  below 200. At 0 the request body is unchanged.

## [0.4.0] — 2026-10-02

Three keyword arguments the API has accepted since the revision chain
shipped and the SDK had never learned, plus the two response fields that
make the chain visible. New public names, so a MINOR under the rule above;
nothing existing changes shape or wire behaviour.

### Added

- **`read(..., include_history=True)` and `recent(..., include_history=True)`**
  ask for superseded revisions alongside live ones (`POST /memory/read` and
  `/memory/recent`, `include_history`). Sent only when `True`, so a request
  against an older core is byte-identical to before.
- **`read(..., fingerprint=...)` and `write(..., fingerprint=...)`**: an exact
  episodic match on a fingerprint given at write time (at most 512
  characters); `ReadResponse.episodic_hit` says whether it hit.
- **`MemoryItem.supersedes` / `.superseded_by` and `RecentItem.supersedes` /
  `.superseded_by`**: the revision chain as the server reports it. Both are
  omitted on the wire when they do not apply, so they default to `[]` and
  `None`; a present `superseded_by` means the item is history.

## [0.3.2] — 2026-10-02

Package metadata and README text only. No public name, signature or request
changes, so this is a PATCH under the rule above.

### Changed

- **The PyPI summary and the README's opening describe the package the way the
  rest of Mnemoverse does:** hosted AI agent memory that learns from outcomes.
  The README now says what the SDK covers (write, search, feedback, the
  `graph()` read, and reading and writing a shared room by its `xroom:`
  address) and what it does not (creating, inviting to and joining rooms,
  which are MCP server tools).
  The opening line and a Quick Start comment that described the retrieval
  mechanism now say what the call does instead.
- **Keywords.** The two that named a retrieval mechanism are dropped; `mcp`,
  `agent-memory` and `feedback` are added.
- **The author email is hello@mnemoverse.com.**

## [0.3.1] — 2026-09-25

### Added

- **`graph()` / `AsyncMnemoClient.graph()`** — bounded read of the
  concept-association graph around caller-supplied `seeds`, matching
  `POST /memory/graph` (live since 2026-09-25). Distinct from `read()`'s
  `expanded_concepts` (names only, discarded weights): returns the actual
  association edges — weight, valence, count, `updated_at` — for a bounded
  neighbourhood, never the whole organization's graph. Bounds: `seeds` 1-20
  items (each ≤200 chars), `depth` 1-3 hops, `limit` 1-500 edges, `min_weight`
  ≥0. `domain="xroom:<room_id>"` reads a room's own store, same as `read()`;
  any other value is inert. New public types: `GraphResponse`, `GraphNode`,
  `GraphEdge`.

- **`supersedes` on `write()`** (sync and async). Pass a list of up to 32
  atom ids (own organization) to mark this write as the correction for them —
  the new atom is stored and every listed one is marked superseded by it, in
  one transaction, matching `POST /memory/write`'s contract. Omitted from the
  request body when not given. Rejected by the server (422) on `write_batch`
  either way; `write_batch` takes raw dicts and forwards them unchanged, so no
  SDK-side model needed updating there.

## [0.3.0] — 2026-09-16

0.2.0's synchronous client failed on every second call. This release fixes
it. If you are running 0.2.0, upgrade.

### Fixed

- **The synchronous client no longer fails on every second call.** In 0.2.0,
  `MnemoClient` ran each call in its own event loop (`asyncio.run`) and closed
  that loop on the way out, while the `httpx.AsyncClient` underneath was kept
  and reused. The pooled keep-alive connection stayed bound to the loop that
  had just been closed, so the next call raised
  `RuntimeError: Event loop is closed`; that failure disposed of the HTTP
  client, the call after it opened a fresh one and succeeded, and the pattern
  repeated. Any script doing two or more calls on one `MnemoClient` hit it,
  including the Quick Start. The client now creates **one** event loop, lazily,
  and keeps it until `close()`, so the connection pool survives between calls.
  `close()` and the new context-manager support (`with MnemoClient() as c:`)
  close the HTTP client and then the loop, in that order; a client that is
  never closed is closed at interpreter exit rather than warning about it. A
  client used from inside a running event loop (a notebook) moves onto a
  worker thread of its own and keeps one loop there too.
  The test suite was green throughout the bug because it mocked httpx at the
  transport layer: no socket, no pooled connection, nothing to strand. The
  suite now talks to a real HTTP/1.1 keep-alive server
  (`tests/keepalive_server.py`), and the regression test does three calls on
  one client, which fails against 0.2.0 and passes here.

- **A `MnemoClient` shared between threads no longer raises at random.** One
  event loop can be driven by one thread at a time, so a second thread calling
  into the same client got `RuntimeError: This event loop is already running`
  instead of its answer. It also depended on where the *first* call came from:
  a client first used from inside a running loop lives on a worker thread of
  its own and was never affected, so the same code worked in a notebook and
  failed in a script. Calls on a shared client are serialised now. That makes
  sharing safe rather than fast, because the calls queue; for throughput give
  each thread its own client, or use `AsyncMnemoClient`. A call that fails on
  the way in no longer leaves its coroutine un-awaited either, which used to
  print `coroutine ... was never awaited` on top of the real error, from an
  unrelated line.

- **An ordinary reference cycle no longer prints a traceback.** A `__del__`
  added earlier in this same unreleased work called `close()`, and closing
  means driving the event loop, which is not allowed inside a garbage
  collection pass: on Windows every collected cycle holding a client wrote
  `Error on reading from the event loop self pipe` and eleven lines of
  traceback. 0.2.0 had no `__del__` and printed nothing, so this was a
  regression introduced inside a fix. `__del__` is gone. The `atexit` hook
  still closes a client that was never closed, which is the case it was added
  for, and a client that is still alive at exit is exactly the case `atexit`
  can reach.

- **A worker event loop that cannot start now says so instead of hanging.**
  The client's loop thread was waited on with no timeout, so a failure before
  the loop signalled ready stopped an ordinary call forever, with no exception
  and no message. The wait is bounded at five seconds, and whatever the thread
  died of is re-raised on the caller's thread with the SDK named.

### Added

- **`api_key` is now optional on `MnemoClient` and `AsyncMnemoClient`.** When
  omitted or empty, the key is read from the `MNEMOVERSE_API_KEY` environment
  variable, matching the MCP server and the other Mnemoverse SDKs. An
  explicit `api_key` argument still always wins over the environment; a
  clear `ValueError` is raised when neither is set. No `.env` file loading
  was added.

- **`MnemoClient` supports `with MnemoClient() as client:`.** The context
  manager calls `close()` on exit, same as calling it directly.

## [0.2.0] — 2026-08-13

First release since 0.1.0. Everything below existed only on `main` until now,
which is its own kind of silence — the incident of 2026-08-11 was about fixes
that never reached the caller, and an unpublished package is the same failure
one layer out.

### Changed

- **The default `base_url` is now `https://core.mnemoverse.com`.** 0.1.0
  shipped `https://api.mnemoverse.com`, a different host that answers 401 —
  so a default-configured 0.1.0 client could not reach the service at all.
  **If you allowlist egress or run through a proxy, permit the new host.**
  Callers who passed `base_url` explicitly are unaffected.
- **A failure the service marks permanent is no longer retried.** The client
  honours a `retryable` flag in the error body instead of deciding from the
  status code alone, so a rejection the server calls final costs one request
  rather than three.

### Added

- **`MnemoError.retryable`** and the `retryable` keyword on `MnemoError` /
  `MnemoRateLimitError` — the server's own verdict on whether a retry could
  ever succeed, `None` when it did not say.

- **`recent()` / `AsyncMnemoClient.recent()`** — the newest-first feed, the
  read that answers "what happened lately" rather than "what do I know about
  X". Complete within one scope by construction, unlike a semantic search.
  With `since` / `until` / `limit` / `cursor` / `exclude_author`, and `domain`
  to page a shared room (rooms are separate stores; an unscoped feed never
  covers them).
- **Temporal parameters on `read()`** — `since`, `until`, `order_by`,
  `exclude_author`.
- **`created_at` and `provenance` on read items.** Both were on the wire and
  the client dropped them on the floor.
- New public types: `RecentResponse`, `RecentItem`, `Provenance`.

### Fixed

- **A rejected request no longer opens the circuit breaker.** A non-retryable
  4xx is the caller's problem, not evidence that the service is unhealthy.
  Before this, five over-length writes tripped the breaker and then blocked
  *valid* writes for 30 seconds — with an error naming the SERVICE, while the
  client stopped issuing HTTP at all, so no server-side trace of the failure
  existed either. Permanent 5xx still count toward breaker health; a
  non-retryable 429 (a quota rejection, i.e. a caller fact) does not.
  Found by code read during the 2026-08-11 incident review
  (`_async_client.py:194-198`) and pinned by tests in `tests/test_client.py`.
- **Validation errors name the field and the limit.** `_extract_detail` read
  only `detail` / `message`; core's 400 has no `detail` and its `message` is
  the generic "Request validation failed", while the field name and the number
  live in `details.errors[0]`. A caller who sent 10,001 characters was told
  only that validation failed. Every failing field is now reported.

## [0.1.0]

Initial release: `read`, `write`, `feedback`, `stats`, `health`, sync and async
clients, retry with a circuit breaker.
