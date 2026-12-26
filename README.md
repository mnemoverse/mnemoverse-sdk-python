[![PyPI version](https://img.shields.io/pypi/v/mnemoverse.svg?color=blue)](https://pypi.org/project/mnemoverse/)
[![Python versions](https://img.shields.io/pypi/pyversions/mnemoverse.svg)](https://pypi.org/project/mnemoverse/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Research: SLoD arXiv](https://img.shields.io/badge/Research-arXiv%3A2603.08965-b31b1b)](https://arxiv.org/abs/2603.08965)

# Mnemoverse Python SDK

Hosted long-term memory for AI agents, from Python. Two calls cover the
basics: `client.write()` saves a memory, and `client.read()` finds it again by
a natural-language query. Pass `domain="user:<id>"` to both to keep each
user's memories apart. Rating a recalled memory as helpful or misleading
re-ranks what comes back next (`client.feedback()`).

Free plan, no credit card: 1,000 queries a day (reads, writes and feedback
combined), 10,000 atoms of storage, 60 requests a minute. Plans and limits:
https://mnemoverse.com/pricing

Shared rooms use the same calls: pass a room's `xroom:` address as
`domain`. The SDK does not create, invite to or join them; those are tools of
the [Mnemoverse MCP server](https://mnemoverse.com/docs/api/mcp-server), which
connects Claude Code, Cursor, VS Code and ChatGPT to the same memory with an
OAuth sign-in or an API key.

## Installation

```bash
pip install mnemoverse
```

## Quick Start

```bash
export MNEMOVERSE_API_KEY=mk_live_YOUR_KEY
```

**Check the key in one command.** It reads the same variable the client reads (in PowerShell, write `$env:MNEMOVERSE_API_KEY` and type `curl.exe`):
```bash
curl -s -H "X-Api-Key: $MNEMOVERSE_API_KEY" https://core.mnemoverse.com/api/v1/memory/stats
```
| The API answers (as of 2026-09-23) | What it means |
|---|---|
| JSON that includes `"total_atoms"` | The key works. |
| `"message":"This API key is not recognized. Check that the whole key was copied, or create a new key at https://console.mnemoverse.com/dashboard/keys."` | The key is wrong or revoked. |
| `"message":"This API key is the placeholder from the documentation, not a real key. Create a key at https://console.mnemoverse.com/dashboard/keys and use it instead (MNEMOVERSE_API_KEY for the MCP server, the X-Api-Key header for REST)."` | `MNEMOVERSE_API_KEY` is still set to the placeholder from the export step above. |
| `"message":"Missing API key. Send X-Api-Key header."` | No key reached the API: the variable is empty or not set in this shell. |

```python
from mnemoverse import MnemoClient

client = MnemoClient()
# or pass it explicitly; an explicit api_key always wins over the environment:
# client = MnemoClient(api_key="mk_live_YOUR_KEY")

# Store a memory
result = client.write(
    "Retry with exponential backoff fixed the timeout issue",
    concepts=["retry", "backoff", "timeout"]
)

# Search by natural-language query
memories = client.read("how to handle timeouts?")

# Rating a recalled memory as helpful (1.0) or misleading (-1.0) re-ranks what comes back next
client.feedback(
    atom_ids=[item.atom_id for item in memories.items],
    outcome=1.0,
    query_concepts=memories.query_concepts
)
```

### Closing the client

`MnemoClient` holds a background event loop and a pooled HTTP connection, so
close it when a script is done. Use it as a context manager,
`with MnemoClient() as client:`, to close automatically on exit, or call
`client.close()` directly. A client left unclosed closes itself at
interpreter exit, which is a fallback rather than something to rely on.

## Async Client

```python
from mnemoverse import AsyncMnemoClient

async with AsyncMnemoClient(api_key="mk_live_YOUR_KEY") as client:
    result = await client.write("async memory", concepts=["async"])
    memories = await client.read("what about async?")
```

## Features

- **Circuit breaker**: 5 failures → open → 30s half-open → probe
- **Retry with backoff**: 3 attempts, rate-limit-aware
- **Sync + async**: `MnemoClient` for scripts, `AsyncMnemoClient` for FastAPI
- **Type-safe**: Pydantic models, full type hints

## Methods

| Method | Description |
|--------|-------------|
| `write(content, concepts, domain, metadata, external_ref, supersedes, fingerprint, occurred_at)` | Store a memory |
| `write_batch(items)` | Store up to 500 memories |
| `read(query, top_k, domain, since, until, order_by, exclude_author, include_history, fingerprint, concept)` | Natural-language search: "what do I know about X" |
| `recent(domain, since, until, exclude_author, limit, cursor, include_history, time_basis, concept)` | Newest-first feed: "what happened lately" |
| `history(atom_id)` | The available revisions of one memory, oldest to newest |
| `graph(seeds, depth, domain, min_weight, limit)` | Bounded read of the concept-association graph around `seeds` |
| `feedback(atom_ids, outcome)` | Report success/failure |
| `stats()` | Memory statistics |
| `health()` | API health check |

Every method exists on both `MnemoClient` (sync) and `AsyncMnemoClient` (async).

### Search or feed?

`read()` answers *what do I know about X* and ranks by relevance. `recent()`
answers *what happened lately* and is complete within one scope by
construction; nothing is skipped, which a ranked search cannot promise.
Reach for `recent()` to resume after a break or to catch up on a shared room.

```python
from mnemoverse import MnemoClient

client = MnemoClient(api_key="mk_live_...")

# Catch up on a shared room. Rooms are SEPARATE stores: pass the address as
# `domain`, or an unscoped feed will not cover them.
page = client.recent(
    domain="xroom:room_01ABC", since="2026-08-01T00:00:00Z", time_basis="added", limit=20
)
for item in page.items:
    print(item.created_at, item.content)

if page.next_cursor:
    page = client.recent(
        domain="xroom:room_01ABC", since="2026-08-01T00:00:00Z", time_basis="added", limit=20,
        cursor=page.next_cursor,
    )
```

`time_basis` picks the time that orders the feed and that `since` and `until`
read. The default, `"event"`, is the date of the event when the write gave one
(see below), otherwise the time the entry was saved. `"added"` is always the
time it was saved. Use `"added"` to ask what is new since your last look: by
event date, an entry saved now about last month falls before `since`.

`concept="deploy"` keeps only the memories that carry that concept, matched
exactly. On `recent()` the list is complete. On `read()` it narrows a search,
and a rare concept can return fewer than `top_k` items.

A cursor is only a position in the feed. It does not carry the filters, so pass
the same arguments again with every page. The service refuses a cursor sent with
the other `time_basis`.

Each item carries `created_at` (when it was saved), `occurred_at` (when it
happened, or `None`) and `provenance` (who wrote it, where from).

### When it happened

A memory about something that happened earlier can carry that date. Pass
`occurred_at` to `write()`, or set it on an item of `write_batch()`:

```python
from datetime import date, datetime, timezone

from mnemoverse import MnemoClient

client = MnemoClient()

client.write("Met Ada at the Lyon office.", occurred_at=date(2026, 11, 4))
client.write_batch([
    {"content": "The export job failed twice.", "occurred_at": "2026-11-05T08:30:00+01:00"},
    {
        "content": "The export job works again.",
        "occurred_at": datetime(2026, 11, 5, 16, 0, tzinfo=timezone.utc),
    },
])
```

- It takes a `datetime`, a `date`, or an ISO 8601 string that starts with a full
  date.
- A time without a UTC offset is read as UTC, and a date alone as 00:00 UTC of
  that day. `datetime.now()` has no offset; `datetime.now(timezone.utc)` does.
- It cannot be changed later. Leave it out when only the month or the year is
  known, for a fact that is still true, and for a plan. Put those dates in
  `content`.
- The service refuses a date before 1970 or more than 5 minutes in the future
  with a `MnemoError` (`status` 400), and nothing is stored. A value that does
  not start with a full date, such as `"2026"` or `"20261104"`, raises
  `ValueError` before any request.

### When a write is refused

The hosted service refuses a write as a duplicate only when its exact text is
already saved in the same domain. That is an answer, not an error, so check the
result. `duplicate_of` is the id of the memory that has the text:

```python
result = client.write("User prefers dark mode.", concepts=["ui"])
if result.duplicate_of is not None:
    print("Already saved as", result.duplicate_of)
elif not result.stored:
    print("Not stored:", result.reason)
```

Nothing sent with a refused write is applied: the saved memory keeps its own
concepts and dates. Each result of `write_batch()` has the same `duplicate_of`
and `reason`.

### What a memory said before

`supersedes` replaces a memory with a new one. The old one is kept, and
`history()` lists the available revisions, oldest to newest, from the id of any
of them:

```python
old = client.read("where is the office?").items[0]
client.write("The office is in Paris.", supersedes=[old.atom_id])

history = client.history(old.atom_id)
for revision in history.revisions:
    print(revision.created_at, revision.content, "(current)" if revision.is_head else "")
if history.truncated or history.dangling:
    print("This is a part of the history.")
```

The service reads a limited number of revisions, so a long history comes back as
a part, with `history.truncated` set. `history.dangling` lists the ids of
revisions that are no longer available. When no revision has `is_head`, the
answer does not say which one is current. For an entry of a shared room the
service answers 404: an entry there cannot be replaced.

## Limits

A plan has three limits: requests a minute, queries a day, and stored
memories. When any of them is hit the API answers 429 and the client raises
`MnemoRateLimitError`. The three call for different things, so check which
one it is:

| Kind of 429 | How to tell | What to do |
|---|---|---|
| Daily limit | `e.is_daily_limit` is `True` | Do not wait and do not retry: it resets at 00:00 UTC. Show `e.reset_at`, or upgrade to continue now. |
| Stored-memory limit, or a plan state that blocks writes | `e.retryable` is `False` and `e.is_daily_limit` is `False` | Waiting does not lift it. For the stored-memory limit, upgrade; `str(e)` says which case it is. Reads keep working. |
| Per-minute rate limit | neither of the above (`e.retryable` is `True`) | Wait `e.retry_after` seconds, then call again. |

```python
import time

from mnemoverse import MnemoClient, MnemoRateLimitError

client = MnemoClient()
try:
    client.write("Retry with exponential backoff fixed the timeout issue")
except MnemoRateLimitError as e:
    if e.is_daily_limit:
        # Here e.retry_after is the time to 00:00 UTC, up to 24 hours:
        # do not sleep on it.
        print(f"Daily limit used up ({e.daily_used}/{e.daily_limit}), resets at {e.reset_at}")
    elif e.retryable is False:
        print(e)  # the stored-memory limit or the plan: the message says which
    else:
        time.sleep(e.retry_after or 1.0)  # per-minute: a short wait, then call again
```

`e.reset_at` is a timezone-aware UTC `datetime`, or `None` when the server
sent no readable time; `e.daily_limit` and `e.daily_used` are integers or
`None`. The client's built-in retry does not wait on a daily or a
stored-memory 429: each is raised after one request.

## Documentation

- [Getting Started](https://mnemoverse.com/docs/api/getting-started)
- [API Reference](https://mnemoverse.com/docs/api/reference)
- [Python SDK Docs](https://mnemoverse.com/docs/api/python-sdk)

## License

MIT
