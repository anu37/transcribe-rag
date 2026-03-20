import logging
from datetime import date
from typing import Optional

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from src.config import settings
from src.embeddings import embed_query as _embed_query
from src.models import SearchResult

logger = logging.getLogger(__name__)


def _row_to_result(row: tuple, score: float) -> SearchResult:
    chunk_id, meeting_id, chunk_type, text, speaker, start_seconds, end_seconds, turn_index = row
    return SearchResult(
        chunk_id=chunk_id,
        meeting_id=meeting_id,
        chunk_type=chunk_type,
        text=text,
        speaker=speaker,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        turn_index=turn_index,
        score=score,
    )


# ─────────────────────────────────────────
# Strategy 1: Speaker + Time (pure SQL, no embedding)
# ─────────────────────────────────────────

def search_speaker_time(
    conn: psycopg.Connection,
    meeting_id: str,
    speaker: str,
    start_secs: int,
    end_secs: int,
) -> list[SearchResult]:
    """Return all speaker_turn chunks matching speaker name and time window."""
    rows = conn.execute(
        """
        SELECT chunk_id, meeting_id, chunk_type, text, speaker,
               start_seconds, end_seconds, turn_index
        FROM chunks
        WHERE meeting_id = %s
          AND chunk_type = 'speaker_turn'
          AND speaker ILIKE %s
          AND start_seconds >= %s
          AND end_seconds   <= %s
        ORDER BY turn_index
        """,
        (meeting_id, f"%{speaker}%", start_secs, end_secs),
    ).fetchall()
    return [_row_to_result(row, score=1.0) for row in rows]


# ─────────────────────────────────────────
# Strategy 2 & 3: Hybrid Search (vector + FTS + RRF)
# ─────────────────────────────────────────

def _vector_search(
    conn: psycopg.Connection,
    query_embedding: np.ndarray,
    chunk_type: Optional[str],
    meeting_ids: Optional[list[str]],
    limit: int,
) -> list[tuple[int, float]]:
    """Returns list of (chunk_id, cosine_score) ordered by score desc."""
    conditions: list[str] = []
    filter_params: list = []

    if chunk_type:
        conditions.append("chunk_type = %s")
        filter_params.append(chunk_type)
    if meeting_ids:
        conditions.append("meeting_id = ANY(%s)")
        filter_params.append(meeting_ids)

    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""

    # embedding appears twice: once for the SELECT score, once for ORDER BY
    all_params = [query_embedding] + filter_params + [query_embedding, limit]

    rows = conn.execute(
        f"""
        SELECT chunk_id, 1 - (embedding <=> %s) AS cosine_score
        FROM chunks
        {where}
        ORDER BY embedding <=> %s
        LIMIT %s
        """,
        all_params,
    ).fetchall()
    return [(row[0], float(row[1])) for row in rows]


def _fts_search(
    conn: psycopg.Connection,
    query_text: str,
    chunk_type: Optional[str],
    meeting_ids: Optional[list[str]],
    limit: int,
) -> list[tuple[int, float]]:
    """Returns list of (chunk_id, fts_rank) ordered by rank desc."""
    conditions = ["fts @@ plainto_tsquery('english', %s)"]
    filter_params: list = [query_text]  # for WHERE fts @@

    if chunk_type:
        conditions.append("chunk_type = %s")
        filter_params.append(chunk_type)
    if meeting_ids:
        conditions.append("meeting_id = ANY(%s)")
        filter_params.append(meeting_ids)

    where = "WHERE " + " AND ".join(conditions)

    # query_text appears twice: once in WHERE fts @@, once in ts_rank()
    all_params = [query_text] + filter_params + [limit]

    rows = conn.execute(
        f"""
        SELECT chunk_id, ts_rank(fts, plainto_tsquery('english', %s)) AS fts_rank
        FROM chunks
        {where}
        ORDER BY fts_rank DESC
        LIMIT %s
        """,
        all_params,
    ).fetchall()
    return [(row[0], float(row[1])) for row in rows]


def _rrf_merge(
    vector_results: list[tuple[int, float]],
    fts_results: list[tuple[int, float]],
    k: int,
    top_n: int,
) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score = 1/(k + rank). Higher is better."""
    scores: dict[int, float] = {}

    for rank, (chunk_id, _) in enumerate(vector_results):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)

    for rank, (chunk_id, _) in enumerate(fts_results):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]


def _fetch_chunks_by_ids(conn: psycopg.Connection, chunk_ids: list[int]) -> dict[int, tuple]:
    if not chunk_ids:
        return {}
    rows = conn.execute(
        """
        SELECT chunk_id, meeting_id, chunk_type, text, speaker,
               start_seconds, end_seconds, turn_index
        FROM chunks
        WHERE chunk_id = ANY(%s)
        """,
        (chunk_ids,),
    ).fetchall()
    return {row[0]: row for row in rows}


def search_hybrid(
    conn: psycopg.Connection,
    query_text: str,
    chunk_type: Optional[str] = None,
    meeting_ids: Optional[list[str]] = None,
) -> list[SearchResult]:
    """
    Hybrid search: vector similarity + full-text search, merged with RRF.
    Returns top_k_rrf results ready for MMR reranking.
    """
    query_embedding = _embed_query(query_text)

    vec_results = _vector_search(conn, query_embedding, chunk_type, meeting_ids, settings.top_k_vector)
    fts_results = _fts_search(conn, query_text, chunk_type, meeting_ids, settings.top_k_fts)

    merged = _rrf_merge(vec_results, fts_results, k=settings.rrf_k, top_n=settings.top_k_rrf)

    chunk_map = _fetch_chunks_by_ids(conn, [cid for cid, _ in merged])

    results = []
    for chunk_id, rrf_score in merged:
        if chunk_id not in chunk_map:
            continue
        results.append(_row_to_result(chunk_map[chunk_id], score=rrf_score))

    return results


# ─────────────────────────────────────────
# Strategy 4: Full meeting (summary)
# ─────────────────────────────────────────

def search_full_meeting(conn: psycopg.Connection, meeting_id: str) -> list[SearchResult]:
    """Retrieve all speaker_turn chunks for a meeting ordered chronologically."""
    rows = conn.execute(
        """
        SELECT chunk_id, meeting_id, chunk_type, text, speaker,
               start_seconds, end_seconds, turn_index
        FROM chunks
        WHERE meeting_id = %s
          AND chunk_type = 'speaker_turn'
        ORDER BY turn_index
        """,
        (meeting_id,),
    ).fetchall()
    return [_row_to_result(row, score=1.0) for row in rows]


# ─────────────────────────────────────────
# Meeting date resolution
# ─────────────────────────────────────────

def resolve_meeting_by_date(conn: psycopg.Connection, target_date: date) -> list[str]:
    """Return meeting IDs whose started_at falls on target_date."""
    rows = conn.execute(
        "SELECT meeting_id FROM meetings WHERE DATE(started_at AT TIME ZONE 'UTC') = %s ORDER BY started_at",
        (target_date,),
    ).fetchall()
    return [row[0] for row in rows]


def list_all_meetings(conn: psycopg.Connection) -> list[dict]:
    """Return all meetings with basic info for display."""
    rows = conn.execute(
        "SELECT meeting_id, started_at, ended_at, project_key, meeting_type FROM meetings ORDER BY started_at"
    ).fetchall()
    return [
        {"meeting_id": r[0], "started_at": r[1], "ended_at": r[2], "project_key": r[3], "meeting_type": r[4]}
        for r in rows
    ]


def resolve_meetings_by_project(conn: psycopg.Connection, project_key: str) -> list[str]:
    """Return meeting IDs belonging to the given project_key (case-insensitive)."""
    rows = conn.execute(
        "SELECT meeting_id FROM meetings WHERE project_key ILIKE %s ORDER BY started_at",
        (project_key,),
    ).fetchall()
    return [row[0] for row in rows]
