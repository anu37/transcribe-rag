from src.config import settings
from src.models import Chunk, Turn


def speaker_turn_chunks(turns: list[Turn]) -> list[Chunk]:
    """One Chunk per Turn — preserves speaker and exact timestamps."""
    return [
        Chunk(
            meeting_id=turn.meeting_id,
            chunk_type="speaker_turn",
            text=turn.text,
            start_seconds=turn.start_seconds,
            end_seconds=turn.end_seconds,
            turn_index=turn.turn_index,
            speaker=turn.speaker,
        )
        for turn in turns
    ]


def rolling_window_chunks(turns: list[Turn]) -> list[Chunk]:
    """
    Sliding window over turns with configurable window size and step.

    Default: window=5 turns, step=2 (50% overlap).
    Each chunk text uses speaker prefixes to preserve attribution:
      "[Alice] Hello there [Bob] Sure let's go [Alice] Great"

    The last window may be smaller than WINDOW_SIZE — include it anyway
    to avoid a gap at the end of the meeting.
    """
    if not turns:
        return []

    window_size = settings.chunk_window_size
    step = settings.chunk_window_step
    chunks: list[Chunk] = []

    i = 0
    while i < len(turns):
        window = turns[i: i + window_size]

        # Build text with speaker prefixes
        parts = [f"[{t.speaker}] {t.text}" for t in window]
        text = " ".join(parts)

        chunks.append(Chunk(
            meeting_id=turns[0].meeting_id,
            chunk_type="rolling_window",
            text=text,
            start_seconds=window[0].start_seconds,
            end_seconds=window[-1].end_seconds,
            turn_index=window[0].turn_index,
            speaker=None,  # multi-speaker window
        ))

        i += step

    return chunks


def build_chunks(turns: list[Turn]) -> list[Chunk]:
    """Return all chunks (speaker_turn + rolling_window) for a list of turns."""
    return speaker_turn_chunks(turns) + rolling_window_chunks(turns)
