"""
Shared embedding utilities with automatic provider selection.

Priority:
  1. OpenAI  — if OPENAI_API_KEY is set (text-embedding-3-small or text-embedding-3-large)
  2. AWS Bedrock Titan V2 — fallback when no OpenAI key is present

Both providers are called with embedding_dims=1024 so the pgvector schema
(VECTOR(1024)) stays unchanged regardless of which provider is active.

Public API (used by embedder.py, search.py, query.py):
  embed_texts(texts)  -> list[list[float] | None]   (batch, None on failure)
  embed_query(text)   -> np.ndarray                  (single, raises on failure)
"""

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import settings

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────
# OpenAI provider
# ─────────────────────────────────────────

_openai_client = None


def _get_openai_client():
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI
        _openai_client = OpenAI(api_key=settings.openai_api_key)
    return _openai_client


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30), reraise=True)
def _openai_embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts via OpenAI. Supports up to 2048 texts per call."""
    client = _get_openai_client()
    response = client.embeddings.create(
        model=settings.openai_embedding_model,
        input=texts,
        dimensions=settings.embedding_dims,
    )
    # response.data is ordered to match input order
    return [item.embedding for item in response.data]


def _embed_texts_openai(texts: list[str]) -> list[list[float] | None]:
    """Batch-embed all texts via OpenAI in chunks of openai_batch_size."""
    batch_size = settings.openai_batch_size
    results: list[list[float] | None] = [None] * len(texts)

    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        logger.info("[OpenAI] Embedding batch %d–%d of %d texts...", i, i + len(batch), len(texts))
        try:
            embeddings = _openai_embed_batch(batch)
            for j, emb in enumerate(embeddings):
                results[i + j] = emb
        except Exception as e:
            logger.error("[OpenAI] Batch %d–%d failed: %s. Skipping.", i, i + len(batch), e)

    return results


# ─────────────────────────────────────────
# AWS Bedrock (Titan Text Embeddings V2) provider
# ─────────────────────────────────────────

_bedrock_client = None


def _get_bedrock_client():
    global _bedrock_client
    if _bedrock_client is None:
        import boto3
        _bedrock_client = boto3.client(
            "bedrock-runtime",
            region_name=settings.aws_region,
            aws_access_key_id=settings.aws_access_key_id or None,
            aws_secret_access_key=settings.aws_secret_access_key or None,
        )
    return _bedrock_client


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30), reraise=True)
def _titan_embed_one(text: str) -> list[float]:
    """Embed a single text via Titan Embeddings V2 (Bedrock has no batch API)."""
    client = _get_bedrock_client()
    body = json.dumps({
        "inputText": text,
        "dimensions": settings.embedding_dims,
        "normalize": True,
    })
    response = client.invoke_model(
        modelId=settings.bedrock_embedding_model,
        body=body,
        accept="application/json",
        contentType="application/json",
    )
    return json.loads(response["body"].read())["embedding"]


def _embed_texts_bedrock(texts: list[str]) -> list[list[float] | None]:
    """Concurrently embed all texts via Titan (one API call per text)."""
    results: list[list[float] | None] = [None] * len(texts)
    futures = {}

    logger.info("[Bedrock/Titan] Embedding %d texts (concurrency=%d)...", len(texts), settings.embed_max_workers)
    with ThreadPoolExecutor(max_workers=settings.embed_max_workers) as executor:
        for i, text in enumerate(texts):
            futures[executor.submit(_titan_embed_one, text)] = i

        for future in as_completed(futures):
            i = futures[future]
            try:
                results[i] = future.result()
            except Exception as e:
                logger.error("[Bedrock/Titan] Failed to embed text at index %d: %s", i, e)

    return results


# ─────────────────────────────────────────
# Public API — provider is selected automatically
# ─────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float] | None]:
    """
    Embed a list of texts using the active provider.
    Returns a list aligned with input: None for any text that failed.

    Provider selected automatically:
      - OpenAI  if OPENAI_API_KEY is set
      - Bedrock Titan V2 otherwise
    """
    if settings.use_openai:
        logger.info("Embedding provider: OpenAI (%s, dims=%d)", settings.openai_embedding_model, settings.embedding_dims)
        return _embed_texts_openai(texts)
    else:
        logger.info("Embedding provider: AWS Bedrock Titan V2 (dims=%d)", settings.embedding_dims)
        return _embed_texts_bedrock(texts)


def embed_query(text: str) -> np.ndarray:
    """
    Embed a single query string using the active provider. Raises on failure.
    """
    if settings.use_openai:
        embeddings = _openai_embed_batch([text])
        return np.array(embeddings[0], dtype=np.float32)
    else:
        embedding = _titan_embed_one(text)
        return np.array(embedding, dtype=np.float32)
