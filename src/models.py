from datetime import datetime
from typing import Optional
from pydantic import BaseModel


# ─────────────────────────────────────────
# Input JSON models (mirror the transcript JSON structure)
# ─────────────────────────────────────────

class Segment(BaseModel):
    start: int  # seconds from meeting start
    end: int
    text: str


class SpeakerBlock(BaseModel):
    speaker: str
    segments: list[Segment]


class MeetingMetadata(BaseModel):
    meeting_id: str
    started_at: datetime
    ended_at: datetime
    project_key: Optional[str] = None
    meeting_type: Optional[str] = None


class MeetingTranscript(BaseModel):
    metadata: MeetingMetadata
    segments: list[SpeakerBlock]


# ─────────────────────────────────────────
# Intermediate representation after flattening
# ─────────────────────────────────────────

class Turn(BaseModel):
    turn_index: int
    speaker: str
    start_seconds: int
    end_seconds: int
    text: str
    meeting_id: str


# ─────────────────────────────────────────
# Chunk written to the database
# ─────────────────────────────────────────

class Chunk(BaseModel):
    meeting_id: str
    chunk_type: str           # 'speaker_turn' | 'rolling_window'
    text: str
    start_seconds: int
    end_seconds: int
    turn_index: int
    speaker: Optional[str]    # None for rolling_window chunks


# ─────────────────────────────────────────
# Search result returned from retrieval
# ─────────────────────────────────────────

class SearchResult(BaseModel):
    chunk_id: int
    meeting_id: str
    chunk_type: str
    text: str
    speaker: Optional[str]
    start_seconds: int
    end_seconds: int
    turn_index: int
    score: float              # RRF score or cosine similarity depending on path
    embedding: Optional[list[float]] = None  # populated by MMR reranker
