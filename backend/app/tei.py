"""TEI cross-encoder adapter. Only scores and indices can affect the ranking."""

import math
import os
from dataclasses import replace
from time import perf_counter

import httpx

from app.observability import event, remaining_timeout, record_usage
from app.retrieval_trace import record_ranking, record_retrieval

MODEL = "BAAI/bge-reranker-v2-m3"


def _scores(rows, size):
    if not isinstance(rows, list) or len(rows) != size:
        raise ValueError("incomplete")
    scores = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid row")
        index, score = row.get("index"), row.get("score")
        if type(index) is not int or not 0 <= index < size or index in scores:
            raise ValueError("invalid index")
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError("invalid score")
        scores[index] = score
    return scores


def rerank_tei(question, candidates, *, top_k):
    started = perf_counter()
    record_usage(MODEL)
    try:
        limit = int(os.getenv("RETRIEVAL_RERANKER_CANDIDATES", "20"))
        threshold = float(os.getenv("TEI_MIN_SCORE", "0.5"))
        timeout = float(os.getenv("TEI_TIMEOUT_SECONDS", "10"))
        if not (1 <= limit <= 20 and 0 <= threshold <= 1 and math.isfinite(timeout) and timeout > 0):
            raise ValueError("invalid TEI limits")
        pool = candidates[:limit]
        texts = [
            "\n".join(
                filter(None, [c.document_title, c.document_number, c.parent_heading, c.child_label, c.child_content])
            )
            for c in pool
        ]
        payload = dict(query=question, texts=texts, raw_scores=False, return_text=False, truncate=False)
        endpoint = os.getenv("TEI_URL", "http://127.0.0.1:18080").rstrip("/")
        record_ranking("rerank_input", pool, model=MODEL)
        response = httpx.post(endpoint + "/rerank", json=payload, timeout=remaining_timeout(timeout), trust_env=False)
        response.raise_for_status()
        scores = _scores(response.json(), len(pool))
    except TimeoutError:
        # The whole turn has expired, not merely the inference service budget.
        record_retrieval("rerank", outcome="deadline", model=MODEL, elapsed_seconds=perf_counter() - started)
        raise
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
        code = "tei_timeout" if isinstance(exc, httpx.TimeoutException) else "tei_unavailable_or_invalid"
        record_retrieval(
            "rerank",
            outcome="fallback",
            model=MODEL,
            error_code=code,
            exception_type=type(exc).__name__,
            elapsed_seconds=perf_counter() - started,
        )
        event("rerank.fallback", model=MODEL, error_code=code, outcome="hybrid_order")
        return None

    order = sorted(range(len(pool)), key=lambda i: -scores[i])
    ranked = [replace(pool[i], score=scores[i], score_kind="tei_rerank") for i in order]
    selected = [c for c in ranked if c.score >= threshold][: min(top_k, 7)]
    record_retrieval(
        "rerank",
        outcome="ranked",
        model=MODEL,
        threshold=threshold,
        scores={str(c.chunk_id): c.score for c in ranked},
        elapsed_seconds=perf_counter() - started,
    )
    record_ranking("rerank_order", ranked)
    event(
        "rerank.completed",
        model=MODEL,
        candidate_count=len(pool),
        evidence_count=len(selected),
        outcome="ranked" if selected else "no_relevant_sources",
    )
    return selected
