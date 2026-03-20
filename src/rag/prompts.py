"""
Claude prompt templates for the RAG pipeline.

All templates use .format() substitution — never f-strings at definition time.
"""

# ─────────────────────────────────────────
# Router: classify intent and extract structured params
# Used with Claude's tool-use (function-calling) to guarantee JSON output.
# ─────────────────────────────────────────

ROUTER_SYSTEM = """You are a query router for a Zoom meeting transcript search system.
Analyze the user's question and extract structured search parameters.
Be precise about speaker names, times, and dates — extract exactly what is stated.
If a field is not mentioned, leave it null."""

ROUTER_TOOL = {
    "name": "route_query",
    "description": "Classify the user's query intent and extract search parameters.",
    "input_schema": {
        "type": "object",
        "properties": {
            "intent": {
                "type": "string",
                "enum": ["speaker_time", "task_lookup", "topic_search", "summary"],
                "description": (
                    "speaker_time: asking what a specific person said at a given time. "
                    "task_lookup: asking about action items, tasks, assignments, follow-ups. "
                    "topic_search: searching for mentions of a topic/keyword across meetings. "
                    "summary: asking for an overview or summary of a meeting."
                ),
            },
            "speaker": {
                "type": ["string", "null"],
                "description": "Speaker name if mentioned (e.g., 'John', 'Alice'). Null if not specified.",
            },
            "time_start_seconds": {
                "type": ["integer", "null"],
                "description": "Start of time window in seconds from meeting start. E.g., '10:00' = 600.",
            },
            "time_end_seconds": {
                "type": ["integer", "null"],
                "description": "End of time window in seconds from meeting start. E.g., '10:30' = 630.",
            },
            "meeting_date_iso": {
                "type": ["string", "null"],
                "description": "Meeting date in YYYY-MM-DD format if mentioned (e.g., 'March 10' → '2026-03-10'). Use current year if unspecified.",
            },
            "keywords": {
                "type": ["string", "null"],
                "description": "Key search terms or topics for vector/FTS search. Rephrase the query to maximize retrieval quality.",
            },
            "project_key": {
                "type": ["string", "null"],
                "description": "Project name to filter meetings by (e.g., 'advisory', 'sus lens', 'IR'). Null if not specified.",
            },
        },
        "required": ["intent"],
    },
}

# ─────────────────────────────────────────
# Answer prompts — one per intent type
# ─────────────────────────────────────────

SPEAKER_TIMELINE_PROMPT = """You are analyzing Zoom meeting transcripts.

The user asked: {user_query}

Below are the relevant transcript excerpts from {speaker} during the requested time window.
Each excerpt shows the timestamp (seconds from meeting start) and spoken text.

TRANSCRIPT EXCERPTS:
{context}

Based only on the transcript above, summarize what {speaker} said during this period.
Include direct quotes where relevant. Note the timestamps.
If the excerpts are empty, say so clearly."""


TASK_ANSWER_PROMPT = """You are analyzing Zoom meeting transcripts to find action items and tasks.

The user asked: {user_query}

Below are the most relevant transcript excerpts. Each shows the meeting date, speaker, timestamp, and text.

TRANSCRIPT EXCERPTS:
{context}

Based only on the excerpts above:
1. List all action items, tasks, and follow-ups mentioned
2. For each item, note: who is responsible (if stated), what needs to be done, and any deadlines
3. Cite the source (speaker name + timestamp) for each item

Format as a numbered list. If no clear tasks are found, say so."""


TOPIC_ANSWER_PROMPT = """You are analyzing Zoom meeting transcripts for mentions of a specific topic.

The user asked: {user_query}

Below are the most relevant transcript excerpts, grouped by meeting. Each shows meeting date, speaker, timestamp, and text.

TRANSCRIPT EXCERPTS:
{context}

Based only on the excerpts above:
1. Summarize all mentions of the topic across the meetings
2. Note who said what and when
3. Highlight any decisions or actions related to the topic

If mentions are from multiple meetings, group them by meeting date."""


SUMMARY_PROMPT = """You are summarizing a Zoom meeting transcript.

Meeting: {meeting_id}
Date: {meeting_date}
Duration: {duration}

FULL TRANSCRIPT (in chronological order):
{context}

Produce a structured meeting summary with these sections:
## Participants
(list all speakers)

## Key Topics Discussed
(bullet points of main discussion areas)

## Decisions Made
(any decisions or conclusions reached)

## Action Items
(tasks assigned, with owner names and deadlines if mentioned)

## Notable Quotes
(1-3 significant direct quotes with speaker attribution)

Be concise. Base the summary only on the transcript above."""
