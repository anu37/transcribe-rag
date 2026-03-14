# RAG System for Zoom Meeting Transcripts — Plan

## Context

Build a RAG pipeline to query Zoom meeting transcripts stored as JSON. Two primary use cases: (1) task/action item extraction from calls, (2) what a specific speaker said at a given time. Also supports topic search and meeting summaries.

**Tech stack:** PostgreSQL + pgvector, Python, Claude claude-sonnet-4-6 (LLM), Voyage AI voyage-3 (embeddings).

---

## Architecture Diagram

```
╔══════════════════════════════════════════════════════════════════╗
║                      INGESTION PIPELINE                          ║
║                                                                  ║
║  JSON File                                                       ║
║     │                                                            ║
║     ▼                                                            ║
║  parser.py ──► Validate + Flatten speaker blocks → Turn list     ║
║     │                                                            ║
║     ▼                                                            ║
║  chunker.py ──► Two chunk types:                                 ║
║     │            • speaker_turn: 1 chunk per speaker block       ║
║     │            • rolling_window: 5 turns, slide by 2 (50% OL) ║
║     ▼                                                            ║
║  embedder.py ──► Voyage AI voyage-3 (batch 128) → upsert pgvector║
╚══════════════════════════════════════════════════════════════════╝

╔══════════════════════════════════════════════════════════════════╗
║                       QUERY PIPELINE                             ║
║                                                                  ║
║  User Query                                                      ║
║     │                                                            ║
║     ▼                                                            ║
║  query.py ── Claude (router + tool-use) ──► intent + params     ║
║     │                                                            ║
║     │  ┌──────────────┬──────────────┬───────────────┐          ║
║     │  │              │              │               │          ║
║     ▼  ▼              ▼              ▼               ▼          ║
║  speaker_time    task_lookup    topic_search      summary        ║
║  SQL filter      Hybrid search  Hybrid search    Full meeting    ║
║  (no vector)     rolling_window both types       speaker_turns   ║
║     │              │              │               │             ║
║     │         RRF merge      RRF merge            │             ║
║     │         MMR rerank     MMR rerank           │             ║
║     │              │              │               │             ║
║     └──────────────┴──────────────┴───────────────┘            ║
║                          │                                       ║
║                          ▼                                       ║
║              Claude claude-sonnet-4-6 (answer generation)        ║
║                          │                                       ║
║                          ▼                                       ║
║                  Answer + Citations                              ║
║              (speaker, timestamp, meeting date)                  ║
╚══════════════════════════════════════════════════════════════════╝

╔══════════════════════════════════════════════════════════════════╗
║                     PostgreSQL + pgvector                        ║
║                                                                  ║
║  meetings table: meeting_id, started_at, ended_at, source_file  ║
║                                                                  ║
║  chunks table:                                                   ║
║    chunk_id, meeting_id, chunk_type, speaker, text,             ║
║    start_seconds, end_seconds, turn_index,                      ║
║    embedding VECTOR(1024),                                       ║
║    fts TSVECTOR (generated, auto-sync)                          ║
║                                                                  ║
║  Indexes: HNSW (vector), GIN (fts), composite (speaker+time)    ║
╚══════════════════════════════════════════════════════════════════╝
```

---

## Key Concepts

### Embeddings & Vector Search

To do semantic search ("find chunks about budget" even if the word "budget" isn't there), text is converted to a **vector** — a list of ~1024 numbers that captures meaning. Two sentences with similar meaning produce vectors that are mathematically "close".

**Voyage AI** is Anthropic's partner embedding service. You send text → they return a 1024-number vector. We use **voyage-3** (1024 dimensions). Batching 128 chunks per API call reduces API calls from 9,000 to ~71 for 50 meetings.

**pgvector** is a PostgreSQL extension that adds a `VECTOR(1024)` column type and finds the closest stored vectors to a query vector — semantic search inside Postgres, no separate vector DB needed.

Flow: `"action items for next sprint"` → Voyage API → `[0.12, -0.45, 0.88, ...]` → stored in `chunks.embedding` → at query time, embed the question the same way → find closest stored vectors.

### Indexes Explained

| Index Type | How it works | Used for |
|---|---|---|
| **HNSW** (vector) | Graph structure linking nearby vectors — finds nearest neighbors in O(log n) | `ORDER BY embedding <=> query_vec LIMIT 20` |
| **GIN** (full-text) | Inverted index: maps each word → set of row IDs — instant keyword lookup | `WHERE fts @@ plainto_tsquery('budget')` |
| **Composite B-tree** | Standard index on multiple columns together | `WHERE meeting_id='x' AND speaker='Alice' AND start_seconds >= 600` |

Without HNSW, semantic search would scan all rows on every query. With HNSW it's near-instant.

### RRF (Reciprocal Rank Fusion)

Merges results from vector search and keyword search into one ranked list:

```
score(chunk) = 1 / (60 + rank_in_vector_list) + 1 / (60 + rank_in_fts_list)
```

Chunks appearing in both lists get a higher combined score. The constant 60 dampens extreme rank advantages.

### MMR (Maximum Marginal Relevance)

Reranks the top RRF results to reduce redundancy. Balances relevance vs. diversity:

```
MMR(d) = λ × sim(query, d) − (1−λ) × max_sim(d, already_selected)
```

Default λ = 0.7 (favor relevance). Uses embeddings already stored in DB — no extra API call.

---

## JSON Input Format

```json
{
  "metadata": {
    "meeting_id": "79751207320",
    "started_at": "2026-03-04T16:10:23Z",
    "ended_at": "2026-03-04T18:27:00Z"
  },
  "segments": [
    {
      "speaker": "Alice",
      "segments": [
        {"start": 0, "end": 5, "text": "Hello everyone"},
        {"start": 5, "end": 10, "text": "let's get started"}
      ]
    },
    {
      "speaker": "Bob",
      "segments": [
        {"start": 10, "end": 15, "text": "Sure, I'll present first"}
      ]
    }
  ]
}
```

- `start` / `end` are seconds from the meeting start
- Each top-level entry in `segments` is a **speaker block** — all consecutive 5-second segments spoken by one person

---

## Project Structure

```
rag-transcript/
├── docker-compose.yml        # pgvector/pgvector:pg16 — auto-applies schema.sql on first start
├── .env                      # API keys and DATABASE_URL (fill this in)
├── requirements.txt          # Python dependencies
├── schema.sql                # PostgreSQL tables + all indexes
├── PLAN.md                   # This file
├── transcripts/              # Drop your JSON transcript files here
├── cli.py                    # Entry point: ingest / query / meetings commands
└── src/
    ├── config.py             # All settings via pydantic-settings (.env)
    ├── models.py             # Pydantic v2 data models
    ├── ingest/
    │   ├── parser.py         # JSON file → MeetingTranscript → list[Turn]
    │   ├── chunker.py        # list[Turn] → speaker_turn + rolling_window chunks
    │   └── embedder.py       # Voyage AI batch embed + idempotent pgvector upsert
    ├── retrieval/
    │   ├── search.py         # 3 retrieval strategies + RRF merge
    │   └── reranker.py       # MMR reranking using stored embeddings
    └── rag/
        ├── prompts.py        # Claude prompt templates + router tool definition
        └── query.py          # RAGHandler.query() — main orchestrator
```

---

## Chunking Strategy

### Step 1 — Flatten Speaker Blocks to Turns

Each top-level speaker block → one `Turn`:
- `text` = join all nested segment texts with a space
- `start_seconds` = first nested segment's `start`
- `end_seconds` = last nested segment's `end`
- `turn_index` = sequential 0-based position in the meeting

### speaker_turn chunks (one per speaker block)

Direct mapping of Turn → Chunk. Preserves speaker name and exact timestamps.

**Used for:** speaker+time queries, meeting summaries (ordered full transcript).

### rolling_window chunks (sliding window over turns)

Groups 5 consecutive turns, stepping by 2 (50% overlap). Text includes speaker prefixes:

```
"[Alice] Hello everyone let's get started [Bob] Sure I'll present [Alice] Great..."
```

`speaker = NULL` (multi-speaker). `turn_index` = first turn in the window.
Last window may be < 5 turns — always included to avoid gaps at meeting end.

**Used for:** task/topic queries where context spans multiple speakers.

**Expected scale:** ~120 turns/meeting × 50 meetings = 6,000 speaker_turn + ~3,000 rolling_window = ~9,000 total chunks.

---

## Database Schema

```sql
CREATE TABLE meetings (
    meeting_id   TEXT PRIMARY KEY,
    started_at   TIMESTAMPTZ NOT NULL,
    ended_at     TIMESTAMPTZ NOT NULL,
    source_file  TEXT,
    ingested_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE chunks (
    chunk_id      BIGSERIAL PRIMARY KEY,
    meeting_id    TEXT NOT NULL REFERENCES meetings(meeting_id) ON DELETE CASCADE,
    text          TEXT NOT NULL,
    chunk_type    TEXT NOT NULL CHECK (chunk_type IN ('speaker_turn', 'rolling_window')),
    start_seconds INTEGER NOT NULL,
    end_seconds   INTEGER NOT NULL,
    turn_index    INTEGER NOT NULL,
    speaker       TEXT,                    -- NULL for rolling_window
    embedding     VECTOR(1024),            -- Voyage AI voyage-3
    fts           TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    created_at    TIMESTAMPTZ DEFAULT NOW(),
    CONSTRAINT uq_chunk UNIQUE (meeting_id, chunk_type, turn_index)  -- idempotent upsert
);

-- HNSW: fast vector similarity (better than IVFFlat at <100k vectors)
CREATE INDEX idx_chunks_hnsw ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m=16, ef_construction=64);
-- GIN: full-text keyword search
CREATE INDEX idx_chunks_fts ON chunks USING GIN (fts);
-- Composite: speaker + time range filter
CREATE INDEX idx_chunks_speaker ON chunks (meeting_id, speaker, start_seconds, end_seconds) WHERE chunk_type = 'speaker_turn';
-- Ordered retrieval for summaries
CREATE INDEX idx_chunks_turn_order ON chunks (meeting_id, turn_index) WHERE chunk_type = 'speaker_turn';
```

---

## Retrieval Strategy Per Query Type

### 1. Speaker + Time (`intent = "speaker_time"`)

**Example:** "What did Alice say between 10:00 and 10:30?"

Pure SQL — no embedding needed:
```sql
SELECT * FROM chunks
WHERE meeting_id = :mid AND chunk_type = 'speaker_turn'
  AND speaker ILIKE '%Alice%'
  AND start_seconds >= 600 AND end_seconds <= 1800
ORDER BY turn_index;
```

### 2. Task / Action Item (`intent = "task_lookup"`)

**Example:** "What tasks were assigned in the March 10 call?"

Hybrid search over `rolling_window` chunks only:
1. Vector search: TOP 20 by cosine similarity
2. FTS search: TOP 20 by `ts_rank`
3. RRF merge → TOP 8
4. MMR rerank (λ=0.7) → TOP 5

### 3. Topic / Keyword (`intent = "topic_search"`)

**Example:** "Find all mentions of budget"

Same hybrid + RRF + MMR as task_lookup, but searches **both** chunk types.
Results are deduplicated by time overlap (>50% overlap → keep higher scorer) and grouped by meeting.

### 4. Meeting Summary (`intent = "summary"`)

**Example:** "Summarize the March 5 meeting"

No vector search. Fetch ALL `speaker_turn` chunks for the meeting ordered by `turn_index`.
Pass full ordered transcript to Claude with a structured summary prompt.
For very long meetings (>300 turns), uses map-reduce: summarize in 40-turn blocks, then summarize the block summaries.

---

## Query Router

Claude uses **tool-use / function-calling** (not plain text JSON) to classify intent and extract structured parameters:

| Field | Type | Example |
|---|---|---|
| `intent` | enum | `"task_lookup"` |
| `speaker` | string \| null | `"Alice"` |
| `time_start_seconds` | int \| null | `600` (= 10:00) |
| `time_end_seconds` | int \| null | `1800` (= 30:00) |
| `meeting_date_iso` | string \| null | `"2026-03-10"` |
| `keywords` | string \| null | `"action items budget approval"` |

Using tool-use guarantees parseable structured output — never brittle "return JSON" prompting.

---

## Setup & Usage

### 1. Fill in `.env`

```env
POSTGRES_PASSWORD=changeme
DATABASE_URL=postgresql://rag_user:changeme@localhost:5432/rag_transcripts
ANTHROPIC_API_KEY=sk-ant-...
VOYAGE_API_KEY=pa-...
```

### 2. Start the database

```bash
docker compose up -d
```

Schema is applied automatically on first start.

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Ingest transcripts

```bash
# Single file
python cli.py ingest transcripts/meeting.json

# Whole directory
python cli.py ingest transcripts/
```

### 5. Query

```bash
python cli.py query "What tasks were assigned in the March 10 call?"
python cli.py query "What did Alice say between 10:00 and 10:30?"
python cli.py query "Find all mentions of budget"
python cli.py query "Summarize the March 5 meeting"

# Show retrieved chunks before the answer
python cli.py query "What action items came out of last week's call?" --verbose

# List all ingested meetings
python cli.py meetings
```

---

## Verification Checklist

- [ ] `docker compose up -d` → `psql $DATABASE_URL -c "\dx"` shows `vector` extension
- [ ] `\d chunks` shows `embedding VECTOR(1024)` and `fts TSVECTOR` columns
- [ ] Ingest 1 file → `speaker_turn` count = number of speaker blocks in JSON
- [ ] Ingest same file twice → chunk count unchanged (idempotent)
- [ ] Speaker+time query returns only matching speaker within time range
- [ ] Keyword known to be in transcript appears in FTS results
- [ ] Each of the 4 intent types routes correctly (test with `--verbose`)
- [ ] `EXPLAIN ANALYZE` on vector query shows HNSW index scan (not seq scan)

---

## Dependencies

| Package | Purpose |
|---|---|
| `anthropic` | Claude LLM + tool-use (query router + answer generation) |
| `voyageai` | Voyage-3 embeddings (1024 dims) |
| `psycopg[binary]` | PostgreSQL driver v3 (not psycopg2) |
| `pgvector` | `register_vector()` numpy adapter for psycopg |
| `pydantic` + `pydantic-settings` | Data models + `.env` loading |
| `click` | CLI framework |
| `numpy` | MMR computation |
| `tenacity` | Exponential backoff for Voyage API rate limits |
