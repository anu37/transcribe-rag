# RAG Transcript System

A Retrieval-Augmented Generation (RAG) system for querying Zoom meeting transcripts. Ask natural-language questions and get answers grounded in your meeting history.

---

## Setup

### Prerequisites

- AWS Aurora PostgreSQL cluster with pgvector extension installed
- Python 3.11+
- Anthropic API key
- OpenAI API key **or** AWS Bedrock access (for embeddings)

### 1. Configure environment

```bash
cp .env.example .env
```

Edit `.env` with your values:

```env
DATABASE_URL=postgresql://<user>:<password>@<aurora-cluster-endpoint>:5432/<dbname>
ANTHROPIC_API_KEY=sk-ant-...

# Choose one embedding provider:
OPENAI_API_KEY=sk-...          # takes priority if set
# or leave blank to use AWS Bedrock Titan V2 (uses your IAM role / AWS CLI profile)
```

### 2. Enable PostgreSQL extensions

Connect to your Aurora instance as the master user and run:

```sql
CREATE EXTENSION IF NOT EXISTS vector;    -- pgvector (already installed per your setup)
CREATE EXTENSION IF NOT EXISTS pg_trgm;   -- for full-text search
```

> These must be created by a user with `rds_superuser`. They live in the `public` schema by default.

### 3. Run the migration

```bash
psql "$DATABASE_URL" -f schema.sql
```

This creates the `standup-agent` schema and all tables/indexes inside it. It is safe to re-run (all statements use `IF NOT EXISTS`).

**Verify:**

```bash
psql "$DATABASE_URL" -c 'SET search_path TO "standup-agent"; \dt'
```

Expected output:
```
          List of relations
    Schema     |   Name   | Type
---------------+----------+-------
 standup-agent | chunks   | table
 standup-agent | meetings | table
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Ingest transcripts

```bash
python cli.py ingest transcripts/
```

### 6. Query

```bash
python cli.py query "What tasks were assigned in the March 10 call?"
python cli.py meetings   # list all ingested meetings
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Database | AWS Aurora PostgreSQL + pgvector |
| Schema | `standup-agent` |
| Embeddings | OpenAI `text-embedding-3-small` or AWS Bedrock Titan V2 (1024 dims) |
| LLM | Anthropic `claude-sonnet-4-6` |
| Vector index | HNSW (cosine distance) |
| FTS index | PostgreSQL `tsvector` + GIN |

---

## Database Schema

All tables live in the `standup-agent` schema. Two tables: `meetings` and `chunks`.

```sql
CREATE TABLE "standup-agent".meetings (
    meeting_id   TEXT PRIMARY KEY,      -- Zoom meeting ID
    started_at   TIMESTAMPTZ NOT NULL,
    ended_at     TIMESTAMPTZ NOT NULL
);

CREATE TABLE "standup-agent".chunks (
    chunk_id      BIGSERIAL PRIMARY KEY,
    meeting_id    TEXT REFERENCES meetings,
    chunk_type    TEXT,                 -- 'speaker_turn' or 'rolling_window'
    text          TEXT,                 -- raw transcript text
    speaker       TEXT,                 -- NULL for rolling_window chunks
    start_seconds INTEGER,             -- seconds from meeting start
    end_seconds   INTEGER,
    turn_index    INTEGER,
    embedding     VECTOR(1024),        -- embedding vector
    fts           TSVECTOR             -- auto-generated, for keyword search
);
```

### Sample rows in the DB

**`speaker_turn` chunk** — one row per speaker block:

```
chunk_id | 1
meeting_id | 82001234567
chunk_type | speaker_turn
speaker    | Sarah Chen
start_secs | 0
end_secs   | 20
turn_index | 0
text       | "Alright everyone, let's get started. Today's agenda is the Q2
             product roadmap. We need to finalize priorities before the end
             of the week."
embedding  | [0.0861, 0.0638, 0.0204, -0.0243, ...] -- 1024 floats
```

**`rolling_window` chunk** — 5 consecutive speaker turns joined together:

```
chunk_id   | 25
meeting_id | 82001234567
chunk_type | rolling_window
speaker    | NULL  (multi-speaker)
start_secs | 0
end_secs   | 95
turn_index | 0   (first turn in window)
text       | "[Sarah Chen] Alright everyone, let's get started. Today's agenda
             is the Q2 product roadmap... [James Patel] Thanks Sarah. I've
             shared the updated roadmap doc... [Sarah Chen] Right. Let's go
             through each one..."
embedding  | [0.0412, -0.0071, 0.0589, ...] -- 1024 floats
```

---

## Chunking Strategy

Each transcript is chunked **two ways** and both are stored:

### 1. `speaker_turn` — one chunk per speaker block

```
Turn 0: [Sarah Chen]  "Alright everyone..."     (0s – 20s)
Turn 1: [James Patel] "Thanks Sarah..."          (20s – 45s)
Turn 2: [Sarah Chen]  "Right. Let's go..."       (45s – 55s)
...
```

Used for: speaker/time queries and meeting summaries. Preserves exact speaker attribution and timestamps.

### 2. `rolling_window` — sliding window of 5 turns, step 2

```
Window 0 (turns 0–4):  [Sarah] ... [James] ... [Sarah] ... [Priya] ... [James] ...
Window 1 (turns 2–6):  [Sarah] ... [Priya] ... [James] ... [Marcus] ... [Sarah] ...
Window 2 (turns 4–8):  [James] ... [Marcus] ... [Sarah] ... [Priya] ... [Marcus] ...
...
```

The **50% overlap** (step=2) means topics that span a turn boundary appear in at least two windows. Speaker names are prefixed inline so the LLM always knows who said what.

Used for: task lookups and topic searches, where context from surrounding turns matters.

**Example for a 24-turn meeting:**
- 24 `speaker_turn` chunks
- 12 `rolling_window` chunks
- **36 total chunks**, 36 embeddings stored

---

## Embeddings

Each chunk's text is embedded into a **1024-dimensional float vector** and stored in the `embedding VECTOR(1024)` column.

```
"Alright everyone, let's get started..."
            ↓  Embedding API
[0.0861, 0.0638, 0.0204, -0.0243, ..., 0.0071]   ← 1024 numbers
```

These numbers capture the *semantic meaning* of the text so that a query like "kick-off the meeting" will be close (high cosine similarity) to "let's get started", even though no words overlap.

A **HNSW index** (Hierarchical Navigable Small World) is built on the embedding column for fast approximate nearest-neighbour search:

```sql
CREATE INDEX idx_chunks_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
```

HNSW is preferred over IVFFlat because it requires no training step and performs well at small-to-medium scale (<100k vectors).

---

## Retrieval Pipeline

Every query goes through 4 stages:

```
User query
    │
    ▼
┌─────────────────────────────┐
│  1. ROUTER (Claude tool-use) │  → intent + structured params
└─────────────────────────────┘
    │
    ▼
┌─────────────────────────────┐
│  2. RETRIEVAL               │  → top-N candidate chunks
│     • Vector search (HNSW)  │
│     • Full-text search (FTS) │
│     • RRF merge             │
└─────────────────────────────┘
    │
    ▼
┌─────────────────────────────┐
│  3. MMR RERANKING           │  → top-5 diverse chunks
└─────────────────────────────┘
    │
    ▼
┌─────────────────────────────┐
│  4. ANSWER (Claude)         │  → final natural-language answer
└─────────────────────────────┘
```

### Stage 1 — Query Routing

Claude classifies the query into one of 4 intents using tool-use (structured JSON output):

| Intent | Trigger | Retrieval strategy |
|---|---|---|
| `speaker_time` | "What did Alice say at 10:00?" | Pure SQL filter by speaker + time |
| `task_lookup` | "What tasks were assigned?" | Hybrid search on `rolling_window` chunks |
| `topic_search` | "What was discussed about auth?" | Hybrid search on all chunks |
| `summary` | "Summarize the March 10 call" | Full meeting `speaker_turn` fetch |

### Stage 2 — Hybrid Search (Vector + FTS + RRF)

For `task_lookup` and `topic_search`, both search methods run in parallel and their results are merged:

**Vector search** — embed the query, find the 20 most semantically similar chunks using cosine distance on the HNSW index.

**Full-text search** — run a PostgreSQL `plainto_tsquery` against the GIN-indexed `fts` column to find the 20 best keyword matches.

**Reciprocal Rank Fusion (RRF)** merges the two ranked lists without needing a common score scale:

```
RRF score = 1 / (k + rank_vector) + 1 / (k + rank_fts)
            where k = 60 (smoothing constant)
```

Each chunk gets a score based on its rank in each list. A chunk that appears in both lists gets a much higher score than one that only appears in one. The top 8 RRF results pass to the next stage.

### Stage 3 — MMR Reranking

**Maximum Marginal Relevance (MMR)** selects the final 5 chunks by balancing two competing goals: relevance to the query vs. diversity among the selected chunks.

```
MMR score = λ × sim(query, chunk) − (1−λ) × max_sim(chunk, already_selected)
            where λ = 0.7
```

**How it works, step by step:**

1. Start with the 8 RRF candidates.
2. Pick the chunk with the highest cosine similarity to the query → add to selected.
3. For each remaining chunk, compute its MMR score:
   - High similarity to query = good (relevance term, weighted 0.7)
   - High similarity to an already-selected chunk = bad (redundancy penalty, weighted 0.3)
4. Pick the chunk with the best MMR score → add to selected.
5. Repeat until 5 chunks are selected.

The result is 5 chunks that are **relevant** to the query but **cover different aspects** — no two near-identical excerpts.

Crucially, embeddings are already stored in the DB, so MMR reranking requires **no extra API calls**.

### Stage 4 — Answer Generation

The 5 reranked chunks are formatted with speaker, timestamp, and meeting date, then passed to Claude as context. Claude generates a structured natural-language answer grounded only in the provided excerpts.

---

## Query Examples

```bash
# Task lookup
python cli.py query "What tasks were assigned in the March 10 call?"

# Topic search
python cli.py query "What was discussed about the onboarding flow?"

# Speaker + time
python cli.py query "What did Sarah say in the first 5 minutes?"

# Summary
python cli.py query "Summarize the March 10 meeting"

# List all meetings
python cli.py meetings
```

---

## Inspecting the Database

Connect to Aurora via psql:

```bash
psql "$DATABASE_URL"
```

Then run:

```sql
-- Set schema for the session
SET search_path TO "standup-agent";

-- List tables and indexes
\dt
\di

-- View all meetings
SELECT meeting_id, started_at, ended_at,
       EXTRACT(EPOCH FROM (ended_at - started_at))/60 AS duration_mins
FROM meetings;

-- Chunk counts per meeting and type
SELECT meeting_id, chunk_type, COUNT(*)
FROM chunks
GROUP BY meeting_id, chunk_type;

-- Browse chunks with readable timestamps
SELECT chunk_id, chunk_type, speaker,
       TO_CHAR(make_interval(secs => start_seconds), 'HH24:MI:SS') AS start,
       LEFT(text, 100) AS preview
FROM chunks
ORDER BY chunk_id
LIMIT 20;
```
