import numpy as np
import psycopg

from src.config import settings
from src.models import SearchResult


def _fetch_embeddings(conn: psycopg.Connection, chunk_ids: list[int]) -> dict[int, np.ndarray]:
    """Fetch stored embeddings from DB for MMR — no extra API call needed."""
    rows = conn.execute(
        "SELECT chunk_id, embedding FROM chunks WHERE chunk_id = ANY(%s)",
        (chunk_ids,),
    ).fetchall()
    return {row[0]: np.array(row[1], dtype=np.float32) for row in rows}


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def mmr_rerank(
    conn: psycopg.Connection,
    results: list[SearchResult],
    query_embedding: np.ndarray,
    k: int | None = None,
    lambda_: float = 0.7,
) -> list[SearchResult]:
    """
    Maximum Marginal Relevance reranking.

    Selects k diverse results by balancing:
      relevance to query (λ)  vs.  similarity to already-selected results (1-λ)

    MMR score = λ * sim(query, d) - (1-λ) * max_sim(d, selected)

    Uses embeddings already stored in the DB — no re-embedding needed.
    """
    if k is None:
        k = settings.top_k_final

    if len(results) <= k:
        return results

    chunk_ids = [r.chunk_id for r in results]
    embeddings = _fetch_embeddings(conn, chunk_ids)

    # Build relevance scores: cosine(query, chunk)
    relevance: dict[int, float] = {
        r.chunk_id: _cosine_similarity(query_embedding, embeddings[r.chunk_id])
        for r in results
        if r.chunk_id in embeddings
    }

    result_map = {r.chunk_id: r for r in results}
    remaining = [r.chunk_id for r in results if r.chunk_id in embeddings]
    selected: list[int] = []

    while len(selected) < k and remaining:
        if not selected:
            # First pick: highest relevance
            best = max(remaining, key=lambda cid: relevance.get(cid, 0.0))
        else:
            selected_embs = [embeddings[cid] for cid in selected]

            def mmr_score(cid: int) -> float:
                rel = relevance.get(cid, 0.0)
                max_sim = max(
                    _cosine_similarity(embeddings[cid], sel_emb)
                    for sel_emb in selected_embs
                )
                return lambda_ * rel - (1 - lambda_) * max_sim

            best = max(remaining, key=mmr_score)

        selected.append(best)
        remaining.remove(best)

    # Return results in MMR-selected order, updating scores to reflect rank
    reranked = []
    for rank, cid in enumerate(selected):
        result = result_map[cid].model_copy()
        result.score = 1.0 / (rank + 1)  # rank-based score for display
        reranked.append(result)

    return reranked
