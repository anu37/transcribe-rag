import logging

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from src.config import settings
from src.embeddings import embed_texts
from src.models import Chunk, MeetingTranscript

logger = logging.getLogger(__name__)


def embed_chunks(chunks: list[Chunk]) -> list[tuple[Chunk, list[float] | None]]:
    """
    Embed all chunks using Amazon Titan via Bedrock (concurrent, no batch API).
    Returns list of (chunk, embedding) pairs. embedding is None if the call failed.
    """
    texts = [c.text for c in chunks]
    logger.info("Embedding %d chunks via Titan Embeddings V2...", len(chunks))

    embeddings = embed_texts(texts)
    return list(zip(chunks, embeddings))


def upsert_meeting(conn: psycopg.Connection, transcript: MeetingTranscript) -> None:
    """Insert or update the meeting record."""
    meta = transcript.metadata
    conn.execute(
        """
        INSERT INTO meetings (meeting_id, started_at, ended_at, project_key, meeting_type)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (meeting_id) DO UPDATE
            SET started_at   = EXCLUDED.started_at,
                ended_at     = EXCLUDED.ended_at,
                project_key  = EXCLUDED.project_key,
                meeting_type = EXCLUDED.meeting_type
        """,
        (meta.meeting_id, meta.started_at, meta.ended_at, meta.project_key, meta.meeting_type),
    )


def upsert_chunks(conn: psycopg.Connection, chunk_embeddings: list[tuple[Chunk, list[float] | None]]) -> int:
    """
    Upsert chunks into the database. Idempotent — safe to re-ingest the same file.
    Returns the number of chunks upserted.
    """
    upserted = 0
    for chunk, embedding in chunk_embeddings:
        if embedding is None:
            logger.warning("Skipping chunk (meeting=%s type=%s turn=%d) — no embedding",
                           chunk.meeting_id, chunk.chunk_type, chunk.turn_index)
            continue

        emb_array = np.array(embedding, dtype=np.float32)
        conn.execute(
            """
            INSERT INTO chunks
                (meeting_id, chunk_type, text, start_seconds, end_seconds, turn_index, speaker, embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (meeting_id, chunk_type, turn_index) DO UPDATE SET
                text          = EXCLUDED.text,
                start_seconds = EXCLUDED.start_seconds,
                end_seconds   = EXCLUDED.end_seconds,
                speaker       = EXCLUDED.speaker,
                embedding     = EXCLUDED.embedding
            """,
            (
                chunk.meeting_id,
                chunk.chunk_type,
                chunk.text,
                chunk.start_seconds,
                chunk.end_seconds,
                chunk.turn_index,
                chunk.speaker,
                emb_array,
            ),
        )
        upserted += 1
    return upserted


def get_connection() -> psycopg.Connection:
    conn = psycopg.connect(settings.database_url)
    register_vector(conn)
    conn.execute('SET search_path TO "standup-agent"')
    return conn