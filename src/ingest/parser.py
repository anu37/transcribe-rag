import json
import logging
from pathlib import Path

from src.models import MeetingTranscript, Turn

logger = logging.getLogger(__name__)


def load_transcript(path: str | Path) -> MeetingTranscript:
    """Parse a JSON transcript file into a validated MeetingTranscript."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return MeetingTranscript.model_validate(data)


def flatten_to_turns(transcript: MeetingTranscript) -> list[Turn]:
    """
    Flatten speaker blocks into an ordered list of Turn objects.

    Each top-level SpeakerBlock becomes one Turn. The text is formed by
    joining all nested segment texts. start/end come from the first/last
    nested segment respectively.
    """
    turns: list[Turn] = []
    meeting_id = transcript.metadata.meeting_id

    for idx, block in enumerate(transcript.segments):
        if not block.segments:
            logger.warning("Speaker block %d for %s has no segments, skipping", idx, meeting_id)
            continue

        text = " ".join(seg.text.strip() for seg in block.segments if seg.text.strip())
        if not text:
            logger.warning("Speaker block %d for %s has empty text, skipping", idx, meeting_id)
            continue

        start = block.segments[0].start
        end = block.segments[-1].end

        # Warn if turns are out of order (Zoom artifact)
        if turns and start < turns[-1].end_seconds:
            logger.warning(
                "Turn %d starts at %ds before previous turn ends at %ds for meeting %s",
                idx, start, turns[-1].end_seconds, meeting_id,
            )

        turns.append(Turn(
            turn_index=len(turns),
            speaker=block.speaker,
            start_seconds=start,
            end_seconds=end,
            text=text,
            meeting_id=meeting_id,
        ))

    return turns
