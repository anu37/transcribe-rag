"""
AWS Lambda handler for RAG query over meeting transcript vectors.

Trigger: API Gateway (HTTP API) or Lambda Function URL
Entry point: lambda_query.handler

Request body (JSON):
    {
        "question": "What tasks were assigned in the March 10 call?",
        "verbose": false          # optional — include routing debug info
    }

Response body (JSON):
    {
        "question": "...",
        "answer": "...",
        "intent": "topic_search"  # router classification
    }

Error response:
    {
        "error": "question field is required"
    }
"""

import json
import logging

logger = logging.getLogger()
logger.setLevel(logging.INFO)


def handler(event, context):
    """Lambda entry point. Accepts API Gateway v2 (HTTP API) or Function URL events."""
    try:
        body = _parse_body(event)
    except (ValueError, json.JSONDecodeError) as exc:
        return _response(400, {"error": str(exc)})

    question = body.get("question", "").strip()
    if not question:
        return _response(400, {"error": "question field is required"})

    verbose = bool(body.get("verbose", False))

    logger.info("Query: %s", question)

    try:
        answer, intent = _run_query(question, verbose=verbose)
    except Exception as exc:
        logger.error("Query failed: %s", exc, exc_info=True)
        return _response(500, {"error": f"Query failed: {str(exc)}"})

    logger.info("Intent: %s | Answer length: %d chars", intent, len(answer))

    return _response(200, {
        "question": question,
        "answer": answer,
        "intent": intent,
    })


def _run_query(question: str, verbose: bool) -> tuple[str, str]:
    """Run the full RAG pipeline and return (answer, intent)."""
    from src.rag.query import RAGHandler

    handler_obj = RAGHandler()

    # Patch _route to capture intent alongside the answer
    original_route = handler_obj._route
    captured = {}

    def _route_and_capture(user_query):
        params = original_route(user_query)
        captured["intent"] = params.get("intent", "topic_search")
        return params

    handler_obj._route = _route_and_capture

    answer = handler_obj.query(question, verbose=verbose)
    intent = captured.get("intent", "unknown")

    return answer, intent


def _parse_body(event: dict) -> dict:
    """
    Extract the JSON body from API Gateway v2 / Function URL events.
    Both formats deliver the raw JSON string in event['body'].
    Direct Lambda invocations pass the payload as the event itself.
    """
    if "body" in event:
        raw = event["body"]
        if isinstance(raw, str):
            return json.loads(raw)
        if isinstance(raw, dict):
            return raw
        raise ValueError("Unexpected body type")
    # Direct invocation — treat the whole event as the payload
    return event


def _response(status_code: int, body: dict) -> dict:
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body),
    }
