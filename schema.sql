-- Enable required extensions (must be in public schema on Aurora RDS)
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- ─────────────────────────────────────────
-- SCHEMA
-- ─────────────────────────────────────────
CREATE SCHEMA IF NOT EXISTS "standup-agent";
SET search_path TO "standup-agent";

-- ─────────────────────────────────────────
-- MEETINGS
-- ─────────────────────────────────────────
CREATE TABLE meetings (
    meeting_id   TEXT PRIMARY KEY,
    started_at   TIMESTAMPTZ NOT NULL,
    ended_at     TIMESTAMPTZ NOT NULL,
    project_key  TEXT,
    meeting_type TEXT,
    source_file  TEXT,
    ingested_at  TIMESTAMPTZ DEFAULT NOW()
);

-- ─────────────────────────────────────────
-- CHUNKS
-- ─────────────────────────────────────────
CREATE TABLE chunks (
    chunk_id      BIGSERIAL PRIMARY KEY,
    meeting_id    TEXT NOT NULL REFERENCES meetings(meeting_id) ON DELETE CASCADE,

    -- Content
    text          TEXT NOT NULL,
    chunk_type    TEXT NOT NULL CHECK (chunk_type IN ('speaker_turn', 'rolling_window')),

    -- Temporal metadata (seconds from meeting start)
    start_seconds INTEGER NOT NULL,
    end_seconds   INTEGER NOT NULL,

    -- Position in the meeting's turn list
    -- For speaker_turn: this turn's index
    -- For rolling_window: the first turn's index in the window
    turn_index    INTEGER NOT NULL,

    -- Speaker name (NULL for rolling_window chunks which span multiple speakers)
    speaker       TEXT,

    -- Vector embedding: Voyage AI voyage-3, 1024 dimensions
    embedding     VECTOR(1024),

    -- Full-text search column: auto-synced with text (generated column)
    fts           TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,

    created_at    TIMESTAMPTZ DEFAULT NOW(),

    -- Idempotent upsert key: re-ingesting same file is safe
    CONSTRAINT uq_chunk UNIQUE (meeting_id, chunk_type, turn_index),
    CONSTRAINT valid_time CHECK (end_seconds >= start_seconds)
);

-- ─────────────────────────────────────────
-- INDEXES
-- ─────────────────────────────────────────

-- HNSW vector index for semantic similarity search.
-- Better than IVFFlat at small-to-medium scale (no training step needed).
-- m=16, ef_construction=64 are good defaults for <100k vectors.
CREATE INDEX idx_chunks_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- GIN inverted index for full-text keyword search
CREATE INDEX idx_chunks_fts
    ON chunks USING GIN (fts);

-- Composite index for speaker+time range queries (most common SQL filter pattern)
CREATE INDEX idx_chunks_speaker
    ON chunks (meeting_id, speaker, start_seconds, end_seconds)
    WHERE chunk_type = 'speaker_turn';

-- Index for fetching all turns of a meeting in order (summary queries)
CREATE INDEX idx_chunks_turn_order
    ON chunks (meeting_id, turn_index)
    WHERE chunk_type = 'speaker_turn';

-- Index to filter vector search by meeting and/or chunk type
CREATE INDEX idx_chunks_meeting_type
    ON chunks (meeting_id, chunk_type);

-- Index for filtering meetings by project
CREATE INDEX idx_meetings_project_key
    ON meetings (project_key);
