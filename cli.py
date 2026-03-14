#!/usr/bin/env python3
"""
CLI for the Zoom Transcript RAG system.

Usage:
  python cli.py ingest transcripts/              # ingest all JSON files in a directory
  python cli.py ingest transcripts/meeting.json  # ingest a single file
  python cli.py query "What tasks were assigned in the March 10 call?"
  python cli.py query "What did Alice say between 10:00 and 10:30?" --verbose
  python cli.py meetings                          # list all ingested meetings
"""

import logging
import sys
from pathlib import Path

import click
import psycopg
from pgvector.psycopg import register_vector

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


@click.group()
def cli():
    """Zoom meeting transcript RAG system."""
    pass


# ─────────────────────────────────────────
# INGEST command
# ─────────────────────────────────────────

@cli.command()
@click.argument("path", type=click.Path(exists=True))
def ingest(path: str):
    """Ingest one JSON transcript file or all JSON files in a directory."""
    # Import here to avoid loading config until command is run
    from src.ingest.chunker import build_chunks
    from src.ingest.embedder import embed_chunks, get_connection, upsert_chunks, upsert_meeting
    from src.ingest.parser import flatten_to_turns, load_transcript

    target = Path(path)
    files = sorted(target.glob("*.json")) if target.is_dir() else [target]

    if not files:
        click.echo("No JSON files found.")
        sys.exit(1)

    total_meetings = 0
    total_chunks = 0

    conn = get_connection()
    try:
        for json_file in files:
            click.echo(f"\nIngesting: {json_file.name}")
            try:
                transcript = load_transcript(json_file)
                meeting_id = transcript.metadata.meeting_id

                turns = flatten_to_turns(transcript)
                click.echo(f"  → {len(turns)} speaker turns")

                chunks = build_chunks(turns)
                click.echo(f"  → {len(chunks)} chunks ({sum(1 for c in chunks if c.chunk_type == 'speaker_turn')} speaker_turn, "
                           f"{sum(1 for c in chunks if c.chunk_type == 'rolling_window')} rolling_window)")

                chunk_embeddings = embed_chunks(chunks)
                click.echo(f"  → Embeddings computed")

                with conn.transaction():
                    upsert_meeting(conn, transcript)
                    n = upsert_chunks(conn, chunk_embeddings)
                click.echo(f"  → {n} chunks upserted for meeting {meeting_id}")

                total_meetings += 1
                total_chunks += n

            except Exception as e:
                logger.error("Failed to ingest %s: %s", json_file.name, e)
                continue

    finally:
        conn.close()

    click.echo(f"\nDone. Ingested {total_meetings} meeting(s), {total_chunks} chunks total.")


# ─────────────────────────────────────────
# QUERY command
# ─────────────────────────────────────────

@cli.command()
@click.argument("question")
@click.option("--verbose", "-v", is_flag=True, help="Show retrieved chunks before the answer.")
def query(question: str, verbose: bool):
    """Ask a question about the meeting transcripts."""
    from src.rag.query import RAGHandler

    click.echo(f"\nQuery: {question}\n")
    handler = RAGHandler()

    try:
        answer = handler.query(question, verbose=verbose)
        click.echo("─" * 60)
        click.echo(answer)
        click.echo("─" * 60)
    except Exception as e:
        logger.error("Query failed: %s", e)
        sys.exit(1)


# ─────────────────────────────────────────
# MEETINGS command
# ─────────────────────────────────────────

@cli.command()
def meetings():
    """List all ingested meetings."""
    from src.ingest.embedder import get_connection
    from src.retrieval.search import list_all_meetings

    conn = get_connection()
    try:
        all_meetings = list_all_meetings(conn)
        if not all_meetings:
            click.echo("No meetings ingested yet.")
            return
        click.echo(f"\n{'Meeting ID':<20} {'Date':<15} {'Started':<25} {'Ended':<25}")
        click.echo("─" * 85)
        for m in all_meetings:
            date_str = m["started_at"].strftime("%Y-%m-%d")
            started = m["started_at"].strftime("%H:%M:%S UTC")
            ended = m["ended_at"].strftime("%H:%M:%S UTC")
            click.echo(f"{m['meeting_id']:<20} {date_str:<15} {started:<25} {ended:<25}")
    finally:
        conn.close()


if __name__ == "__main__":
    cli()
