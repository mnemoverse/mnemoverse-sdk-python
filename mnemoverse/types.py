"""Pydantic models matching mnemoverse-core REST API schemas.

Source of truth: mnemoverse-core/src/mnemo/api/schemas.py
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel


# --- Write ---


class WriteResponse(BaseModel):
    """What the service did with one write.

    A refused write is an answer, not an error: ``stored`` is ``False`` and
    ``reason`` says why. When the exact text is already saved in the same
    domain, ``duplicate_of`` is the id of the memory that has it (and
    ``reason`` is ``"exact_duplicate"``). It is ``None`` in every other case,
    so ``duplicate_of is not None`` is the whole test for an exact duplicate.
    """

    stored: bool
    atom_id: UUID | None = None
    importance: float = 0.0
    reason: str = ""
    duplicate_of: UUID | None = None
    # Always present on the wire per WriteResponseSchema: "[] when supersedes
    # was omitted or empty". The default here is only a fallback for a server
    # that predates the field.
    superseded: list[UUID] = []


class WriteBatchItemResult(BaseModel):
    """What the service did with one item of a batch.

    A refused item has ``reason`` and, for an exact duplicate,
    ``duplicate_of``, both as in :class:`WriteResponse`. An item that failed
    has ``error``.
    """

    index: int
    stored: bool
    atom_id: UUID | None = None
    importance: float = 0.0
    reason: str = ""
    error: str | None = None
    duplicate_of: UUID | None = None


class WriteBatchResponse(BaseModel):
    total_count: int
    stored_count: int
    results: list[WriteBatchItemResult]


# --- Read ---


class Provenance(BaseModel):
    """Who recorded a memory, when the server was told.

    Omitted entirely for entries written before provenance existed, which is why
    every field is optional and the whole object is nullable on an item.
    """

    principal: str | None = None
    agent: str | None = None
    agent_name: str | None = None
    client_env: str | None = None
    is_external: bool | None = None


class MemoryItem(BaseModel):
    atom_id: UUID
    content: str
    relevance: float
    similarity: float
    valence: float
    importance: float
    source: str
    concepts: list[str]
    domain: str
    metadata: dict[str, Any] = {}
    # The server has returned both of these since the temporal read shipped; the
    # SDK was parsing responses without them, so callers saw a memory with no
    # timestamp and no author even when the API sent both.
    created_at: datetime | None = None
    provenance: Provenance | None = None
    # When the remembered thing happened, in UTC. Omitted on the wire when the
    # write gave no ``occurred_at``; the item's time is then ``created_at``.
    occurred_at: datetime | None = None
    # Revision chain, reported as a fact of the data regardless of server
    # settings. Both are OMITTED on the wire when they do not apply: an item
    # that replaced nothing has no ``supersedes``; the live tip has no
    # ``superseded_by``. Present ``superseded_by`` means the item is history.
    supersedes: list[UUID] = []
    superseded_by: UUID | None = None


class RecentItem(BaseModel):
    """One entry of the queryless feed.

    Deliberately not a MemoryItem: the feed does no ranking, so relevance and
    similarity would be meaningless numbers rather than absent ones.

    ``created_at`` is when the entry was saved. ``occurred_at`` is when the
    remembered thing happened, ``None`` when the write gave no such date.
    """

    atom_id: UUID
    content: str
    domain: str
    created_at: datetime
    occurred_at: datetime | None = None
    concepts: list[str] = []
    provenance: Provenance | None = None
    supersedes: list[UUID] = []
    superseded_by: UUID | None = None


class RecentResponse(BaseModel):
    items: list[RecentItem]
    next_cursor: str | None = None


class ReadResponse(BaseModel):
    items: list[MemoryItem]
    episodic_hit: bool
    query_concepts: list[str]
    expanded_concepts: list[str]
    search_time_ms: float


# --- History ---


class HistoryRevision(BaseModel):
    """One revision of a memory.

    ``id`` is the id other responses call ``atom_id``. ``is_head`` is ``True``
    for the current revision, the one nothing has replaced.
    """

    id: UUID
    content: str
    domain: str
    created_at: datetime
    is_head: bool
    concepts: list[str] = []
    # Omitted on the wire when they do not apply, as on a read item.
    supersedes: list[UUID] = []
    superseded_by: UUID | None = None


class HistoryResponse(BaseModel):
    """The available revisions of one memory, oldest to newest.

    ``atom_id`` is the id that was asked about. ``dangling`` lists the ids this
    history points to that are no longer available; when the revision that
    replaced the last one is among them, no revision has ``is_head``.
    ``truncated`` is ``True`` when the service stopped before it had read the
    whole history, so ``revisions`` is a part of it. Without a revision that has
    ``is_head`` the answer does not say which one is current.
    """

    atom_id: UUID
    revisions: list[HistoryRevision]
    dangling: list[UUID] = []
    truncated: bool = False


# --- Feedback ---


class FeedbackResponse(BaseModel):
    updated_count: int
    avg_valence: float
    coactivation_edges: int = 0


# --- Stats ---


class StatsResponse(BaseModel):
    total_atoms: int
    episodes: int
    prototypes: int
    singletons: int
    hebbian_edges: int
    episodic_fingerprints: int
    domains: list[str]
    avg_valence: float
    avg_importance: float


# --- Graph ---


class GraphNode(BaseModel):
    """One concept in the returned association graph."""

    concept: str
    degree: int


class GraphEdge(BaseModel):
    """One association edge, as stored in ``mnemo.hebbian_edges``.

    Undirected by construction: ``source``/``target`` reflect storage order
    (``min``/``max`` of the concept pair), not the order the concepts were
    learned in.
    """

    source: str
    target: str
    weight: float
    valence: float
    count: int
    updated_at: datetime


class GraphResponse(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    truncated: bool
    min_weight_applied: float


# --- Health ---


class HealthResponse(BaseModel):
    status: str
    database: bool
    version: str
