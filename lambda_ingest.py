"""
AWS Lambda handler for S3-triggered transcript ingestion.

Trigger: S3 ObjectCreated events on s3://YOUR_BUCKET/standup-agent/transcripts/*.json
Entry point: lambda_ingest.handler

The handler downloads the JSON file from S3 to /tmp, then runs the same
ingest pipeline used by the local CLI (parse → chunk → embed → upsert).
"""

import json
import logging
import tempfile
from pathlib import Path

import boto3

logger = logging.getLogger()
logger.setLevel(logging.INFO)


def handler(event, context):
    """Lambda entry point. Processes one or more S3 ObjectCreated records."""
    s3 = boto3.client("s3")
    records = event.get("Records", [])

    if not records:
        logger.warning("Event contained no Records — nothing to do")
        return {"statusCode": 200, "body": "no records"}

    results = []

    for record in records:
        bucket = record["s3"]["bucket"]["name"]
        key = record["s3"]["object"]["key"]

        # Guard: only process JSON files under the expected prefix
        if not key.startswith("standup-agent/transcripts/") or not key.endswith(".json"):
            logger.info("Skipping %s — outside watched prefix or not JSON", key)
            continue

        filename = Path(key).name
        tmp_path = Path(tempfile.gettempdir()) / filename

        logger.info("Downloading s3://%s/%s", bucket, key)
        s3.download_file(bucket, key, str(tmp_path))

        try:
            _ingest_file(tmp_path)
            results.append({"key": key, "status": "ok"})
            logger.info("Ingestion complete: %s", key)
        except Exception as exc:
            logger.error("Ingestion failed for %s: %s", key, exc, exc_info=True)
            results.append({"key": key, "status": "error", "error": str(exc)})
        finally:
            tmp_path.unlink(missing_ok=True)

    return {"statusCode": 200, "body": json.dumps(results)}


def _ingest_file(path: Path) -> None:
    """Run the full ingest pipeline for a single transcript file."""
    from src.ingest.chunker import build_chunks
    from src.ingest.embedder import embed_chunks, get_connection, upsert_chunks, upsert_meeting
    from src.ingest.parser import flatten_to_turns, load_transcript

    transcript = load_transcript(path)
    meeting_id = transcript.metadata.meeting_id
    logger.info("Parsed transcript: meeting_id=%s", meeting_id)

    turns = flatten_to_turns(transcript)
    logger.info("  %d speaker turns", len(turns))

    chunks = build_chunks(turns)
    logger.info("  %d chunks (%d speaker_turn, %d rolling_window)",
                len(chunks),
                sum(1 for c in chunks if c.chunk_type == "speaker_turn"),
                sum(1 for c in chunks if c.chunk_type == "rolling_window"))

    chunk_embeddings = embed_chunks(chunks)

    conn = get_connection()
    try:
        with conn.transaction():
            upsert_meeting(conn, transcript)
            n = upsert_chunks(conn, chunk_embeddings)
        logger.info("  Upserted %d chunks for meeting %s", n, meeting_id)
    finally:
        conn.close()
