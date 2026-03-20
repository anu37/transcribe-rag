import json
import logging
from datetime import date, datetime, timezone
from typing import Optional

import anthropic
import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from src.config import settings
from src.embeddings import embed_query as _embed_query_fn
from src.ingest.embedder import get_connection
from src.models import SearchResult
from src.rag.prompts import (
    ROUTER_SYSTEM,
    ROUTER_TOOL,
    SPEAKER_TIMELINE_PROMPT,
    TASK_ANSWER_PROMPT,
    TOPIC_ANSWER_PROMPT,
    SUMMARY_PROMPT,
)
from src.retrieval.reranker import mmr_rerank
from src.retrieval.search import (
    list_all_meetings,
    resolve_meeting_by_date,
    resolve_meetings_by_project,
    search_full_meeting,
    search_hybrid,
    search_speaker_time,
)

logger = logging.getLogger(__name__)


def _fmt_seconds(seconds: int) -> str:
    """Format seconds as HH:MM:SS."""
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def _fmt_result(r: SearchResult, meeting_date: str = "") -> str:
    """Format a SearchResult for inclusion in a Claude prompt."""
    ts = _fmt_seconds(r.start_seconds)
    speaker_part = f"[{r.speaker}] " if r.speaker else ""
    date_part = f"[{meeting_date}] " if meeting_date else f"[meeting {r.meeting_id}] "
    return f"{date_part}{speaker_part}@ {ts}: {r.text}"


class RAGHandler:
    def __init__(self):
        self.claude = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    def _embed_query(self, text: str) -> np.ndarray:
        return _embed_query_fn(text)

    # ─────────────────────────────────────────
    # Step 1: Route query → extract intent + params
    # ─────────────────────────────────────────

    def _route(self, user_query: str) -> dict:
        """Use Claude tool-use to classify intent and extract structured params."""
        response = self.claude.messages.create(
            model=settings.llm_model,
            max_tokens=512,
            system=ROUTER_SYSTEM,
            messages=[{"role": "user", "content": user_query}],
            tools=[ROUTER_TOOL],
            tool_choice={"type": "tool", "name": "route_query"},
        )

        for block in response.content:
            if block.type == "tool_use" and block.name == "route_query":
                return block.input

        raise ValueError("Router did not return tool use output")

    # ─────────────────────────────────────────
    # Step 2: Resolve meeting IDs from params
    # ─────────────────────────────────────────

    def _resolve_meetings(self, conn: psycopg.Connection, params: dict) -> Optional[list[str]]:
        """Resolve meeting IDs from date and/or project_key filters. Returns None if no filter specified."""
        meeting_date_iso = params.get("meeting_date_iso")
        project_key = params.get("project_key")

        date_ids: Optional[list[str]] = None
        project_ids: Optional[list[str]] = None

        if meeting_date_iso:
            try:
                target = date.fromisoformat(meeting_date_iso)
                date_ids = resolve_meeting_by_date(conn, target)
                if not date_ids:
                    logger.info("No meetings found on %s", meeting_date_iso)
            except ValueError:
                logger.warning("Could not parse date: %s", meeting_date_iso)

        if project_key:
            project_ids = resolve_meetings_by_project(conn, project_key)
            if not project_ids:
                logger.info("No meetings found for project_key=%s", project_key)

        # Intersect if both filters are present, otherwise use whichever is set
        if date_ids is not None and project_ids is not None:
            combined = [mid for mid in date_ids if mid in project_ids]
            return combined
        if date_ids is not None:
            return date_ids
        if project_ids is not None:
            return project_ids
        return None

    # ─────────────────────────────────────────
    # Step 3: Retrieve chunks per intent
    # ─────────────────────────────────────────

    def _retrieve_speaker_time(
        self, conn: psycopg.Connection, params: dict, meeting_ids: Optional[list[str]]
    ) -> list[SearchResult]:
        speaker = params.get("speaker") or ""
        t_start = params.get("time_start_seconds") or 0
        t_end = params.get("time_end_seconds") or 99999

        if not meeting_ids:
            # No date specified — search across all meetings
            all_meetings = list_all_meetings(conn)
            meeting_ids = [m["meeting_id"] for m in all_meetings]

        results = []
        for mid in meeting_ids:
            results.extend(search_speaker_time(conn, mid, speaker, t_start, t_end))
        return results

    def _retrieve_task_or_topic(
        self,
        conn: psycopg.Connection,
        params: dict,
        meeting_ids: Optional[list[str]],
        chunk_type: Optional[str],
        user_query: str,
    ) -> tuple[list[SearchResult], np.ndarray]:
        keywords = params.get("keywords") or user_query
        results = search_hybrid(conn, keywords, chunk_type=chunk_type, meeting_ids=meeting_ids)
        query_embedding = self._embed_query(keywords)
        reranked = mmr_rerank(conn, results, query_embedding)
        return reranked, query_embedding

    def _retrieve_summary(
        self, conn: psycopg.Connection, meeting_ids: Optional[list[str]]
    ) -> tuple[list[SearchResult], Optional[str]]:
        if not meeting_ids:
            all_meetings = list_all_meetings(conn)
            if not all_meetings:
                return [], None
            # Default to most recent meeting
            meeting_ids = [all_meetings[-1]["meeting_id"]]
            logger.info("No date specified for summary, using most recent meeting: %s", meeting_ids[0])

        return search_full_meeting(conn, meeting_ids[0]), meeting_ids[0]

    # ─────────────────────────────────────────
    # Step 4: Generate answer with Claude
    # ─────────────────────────────────────────

    def _get_meeting_date_str(self, conn: psycopg.Connection, meeting_id: str) -> str:
        row = conn.execute(
            "SELECT started_at FROM meetings WHERE meeting_id = %s", (meeting_id,)
        ).fetchone()
        if row:
            return row[0].strftime("%B %d, %Y")
        return meeting_id

    def _generate_speaker_time(self, results: list[SearchResult], params: dict, user_query: str) -> str:
        speaker = params.get("speaker") or "the speaker"
        context = "\n".join(_fmt_result(r) for r in results) if results else "(no matching segments found)"
        prompt = SPEAKER_TIMELINE_PROMPT.format(
            user_query=user_query, speaker=speaker, context=context
        )
        resp = self.claude.messages.create(
            model=settings.llm_model,
            max_tokens=1500,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text

    def _generate_task(self, results: list[SearchResult], user_query: str, conn: psycopg.Connection) -> str:
        lines = []
        for r in results:
            date_str = self._get_meeting_date_str(conn, r.meeting_id)
            lines.append(_fmt_result(r, meeting_date=date_str))
        context = "\n".join(lines) if lines else "(no relevant segments found)"
        prompt = TASK_ANSWER_PROMPT.format(user_query=user_query, context=context)
        resp = self.claude.messages.create(
            model=settings.llm_model,
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text

    def _generate_topic(self, results: list[SearchResult], user_query: str, conn: psycopg.Connection) -> str:
        lines = []
        for r in results:
            date_str = self._get_meeting_date_str(conn, r.meeting_id)
            lines.append(_fmt_result(r, meeting_date=date_str))
        context = "\n".join(lines) if lines else "(no relevant segments found)"
        prompt = TOPIC_ANSWER_PROMPT.format(user_query=user_query, context=context)
        resp = self.claude.messages.create(
            model=settings.llm_model,
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text

    def _generate_summary(
        self, results: list[SearchResult], meeting_id: str, conn: psycopg.Connection
    ) -> str:
        row = conn.execute(
            "SELECT started_at, ended_at FROM meetings WHERE meeting_id = %s", (meeting_id,)
        ).fetchone()

        meeting_date = row[0].strftime("%B %d, %Y") if row else "Unknown"
        if row:
            duration_secs = int((row[1] - row[0]).total_seconds())
            duration = _fmt_seconds(duration_secs)
        else:
            duration = "Unknown"

        lines = []
        for r in results:
            ts = _fmt_seconds(r.start_seconds)
            lines.append(f"[{r.speaker}] ({ts}): {r.text}")

        # Map-reduce for very long meetings (>300 turns ≈ 150k+ tokens)
        if len(lines) > 300:
            lines = self._map_reduce_transcript(lines)

        context = "\n".join(lines)
        prompt = SUMMARY_PROMPT.format(
            meeting_id=meeting_id,
            meeting_date=meeting_date,
            duration=duration,
            context=context,
        )
        resp = self.claude.messages.create(
            model=settings.llm_model,
            max_tokens=3000,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text

    def _map_reduce_transcript(self, lines: list[str], block_size: int = 40) -> list[str]:
        """Summarize transcript in blocks, then return block summaries as the new 'lines'."""
        block_summaries = []
        for i in range(0, len(lines), block_size):
            block = "\n".join(lines[i: i + block_size])
            resp = self.claude.messages.create(
                model=settings.llm_model,
                max_tokens=400,
                messages=[{
                    "role": "user",
                    "content": f"Briefly summarize this transcript segment (2-3 sentences):\n\n{block}",
                }],
            )
            block_summaries.append(f"[Block {i // block_size + 1}] {resp.content[0].text}")
        return block_summaries

    # ─────────────────────────────────────────
    # Main entry point
    # ─────────────────────────────────────────

    def query(self, user_query: str, verbose: bool = False) -> str:
        """Full RAG pipeline: route → retrieve → rerank → generate."""
        conn = get_connection()

        try:
            # Route
            params = self._route(user_query)
            intent = params.get("intent", "topic_search")
            logger.info("Intent: %s | Params: %s", intent, params)

            if verbose:
                print(f"\n[Router] intent={intent} params={json.dumps(params, indent=2)}\n")

            # Resolve meetings
            meeting_ids = self._resolve_meetings(conn, params)

            # Retrieve + Generate
            if intent == "speaker_time":
                results = self._retrieve_speaker_time(conn, params, meeting_ids)
                if verbose:
                    _print_results(results)
                return self._generate_speaker_time(results, params, user_query)

            elif intent == "task_lookup":
                results, _ = self._retrieve_task_or_topic(
                    conn, params, meeting_ids, chunk_type="rolling_window", user_query=user_query
                )
                if verbose:
                    _print_results(results)
                return self._generate_task(results, user_query, conn)

            elif intent == "topic_search":
                results, _ = self._retrieve_task_or_topic(
                    conn, params, meeting_ids, chunk_type=None, user_query=user_query
                )
                if verbose:
                    _print_results(results)
                return self._generate_topic(results, user_query, conn)

            elif intent == "summary":
                results, meeting_id = self._retrieve_summary(conn, meeting_ids)
                if not meeting_id:
                    return "No meetings found in the database."
                if verbose:
                    print(f"[Summary] Using meeting: {meeting_id}, {len(results)} turns\n")
                return self._generate_summary(results, meeting_id, conn)

            else:
                # Fallback to topic search
                results, _ = self._retrieve_task_or_topic(
                    conn, params, meeting_ids, chunk_type=None, user_query=user_query
                )
                return self._generate_topic(results, user_query, conn)

        finally:
            conn.close()


def _print_results(results: list[SearchResult]) -> None:
    print(f"[Retrieval] {len(results)} results:")
    for r in results:
        ts = _fmt_seconds(r.start_seconds)
        print(f"  chunk_id={r.chunk_id} meeting={r.meeting_id} speaker={r.speaker} @{ts} score={r.score:.3f}")
        print(f"  {r.text[:100]}...")
    print()
