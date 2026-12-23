"""Run the source-labeled vector, keyword, and hybrid retrieval baseline."""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.bm25 import BM25_SCHEMA
from app.database import engine
from app.embedding import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL
from app.hybrid_retrieval import RRF_CONSTANT, search
from app.models import LegalChunk, LegalDocument
from app.vector_store import QDRANT_COLLECTION, get_qdrant_client
from scripts.audit_index_sync import load_database_snapshot


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODES = ("vector", "keyword", "hybrid")
DEFAULT_TOP_K = 5
DEFAULT_CANDIDATE_K = 20
EXCERPT_LIMIT = 600


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate vector, keyword, and hybrid retrieval against "
            "a source-labeled question dataset."
        )
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True, help="Local JSON dataset with chunk IDs from your own index.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path for the JSON run report; defaults to evaluation/runs/.",
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=DEFAULT_CANDIDATE_K,
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate dataset and gold IDs without calling retrieval or embeddings.",
    )
    args = parser.parse_args()

    if not 1 <= args.top_k <= args.candidate_k <= 20:
        parser.error("Cần thỏa mãn: 1 <= top-k <= candidate-k <= 20.")

    return args


def load_dataset(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    try:
        dataset = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Dataset JSON không hợp lệ: {exc}") from exc

    cases = dataset.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Dataset phải có danh sách cases không rỗng.")

    seen_case_ids: set[str] = set()
    for case in cases:
        case_id = case.get("id")
        question = case.get("question")
        scope = case.get("scope")
        expected_ids = case.get("expected_chunk_ids")

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("Mỗi case phải có id không rỗng.")
        if case_id in seen_case_ids:
            raise ValueError(f"Case ID bị lặp: {case_id}")
        seen_case_ids.add(case_id)

        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Case {case_id} thiếu câu hỏi.")
        if scope not in {"in_corpus", "out_of_corpus"}:
            raise ValueError(f"Case {case_id} có scope không hợp lệ.")
        if not isinstance(expected_ids, list):
            raise ValueError(
                f"Case {case_id} phải có expected_chunk_ids dạng list."
            )
        if scope == "in_corpus" and not expected_ids:
            raise ValueError(
                f"Case trong corpus {case_id} cần ít nhất một nguồn chuẩn."
            )
        if scope == "out_of_corpus" and expected_ids:
            raise ValueError(
                f"Case ngoài corpus {case_id} không được có nguồn chuẩn."
            )
        if len(expected_ids) != len(set(expected_ids)):
            raise ValueError(f"Case {case_id} có expected chunk ID bị lặp.")

    return dataset, hashlib.sha256(raw).hexdigest()


def validate_gold_sources(dataset: dict) -> tuple[dict, str]:
    expected, raw_child_ids, counts = load_database_snapshot()
    valid_child_ids = set(expected)
    absent: list[tuple[str, str]] = []

    for case in dataset["cases"]:
        for chunk_id in case["expected_chunk_ids"]:
            if chunk_id not in valid_child_ids:
                absent.append((case["id"], chunk_id))

    if absent:
        examples = ", ".join(
            f"{case_id}:{chunk_id}" for case_id, chunk_id in absent[:5]
        )
        raise ValueError(
            "Gold chunk ID không còn là child hợp lệ trong PostgreSQL: "
            f"{examples}"
        )

    corpus_material = "\n".join(
        f"{chunk_id}:{expected[chunk_id]['embedding_input_sha256']}"
        for chunk_id in sorted(expected)
    )
    corpus_fingerprint = hashlib.sha256(
        corpus_material.encode("utf-8")
    ).hexdigest()
    counts["children_without_valid_parent_or_document"] = (
        len(raw_child_ids - valid_child_ids)
    )
    return counts, corpus_fingerprint


def load_collection_snapshot() -> dict:
    client = get_qdrant_client()
    try:
        info = client.get_collection(QDRANT_COLLECTION)
        return {
            "status": str(info.status),
            "points_count": info.points_count,
            "indexed_vectors_count": info.indexed_vectors_count,
            "dense_dimensions": getattr(
                info.config.params.vectors,
                "size",
                None,
            ),
            "dense_distance": str(
                getattr(info.config.params.vectors, "distance", None)
            ),
            "sparse_vector_names": sorted(
                (info.config.params.sparse_vectors or {}).keys()
            ),
        }
    finally:
        client.close()


def load_document_counts() -> list[dict]:
    with Session(engine) as session:
        rows = session.execute(
            select(
                LegalChunk.document_id,
                LegalDocument.title,
                func.count(LegalChunk.id).label("child_count"),
            )
            .join(LegalDocument, LegalChunk.document_id == LegalDocument.id)
            .where(LegalChunk.parent_id.is_not(None))
            .group_by(LegalChunk.document_id, LegalDocument.title)
            .order_by(LegalDocument.title)
        ).all()
    return [
        {
            "document_id": str(document_id),
            "title": title,
            "child_count": child_count,
        }
        for document_id, title, child_count in rows
    ]


def serialize_result(result: object, expected_ids: set[str], scope: str) -> dict:
    content = result.child_content
    return {
        "chunk_id": str(result.chunk_id),
        "rank": None,
        "relevant": (
            str(result.chunk_id) in expected_ids
            if scope == "in_corpus"
            else None
        ),
        "score": float(result.score),
        "score_kind": result.score_kind,
        "vector_rank": result.vector_rank,
        "keyword_rank": result.keyword_rank,
        "document_title": result.document_title,
        "document_number": result.document_number,
        "source_filename": result.source_filename,
        "parent_heading": result.parent_heading,
        "child_label": result.child_label,
        "page_start": result.page_start,
        "page_end": result.page_end,
        "excerpt": (
            content[:EXCERPT_LIMIT]
            + ("…" if len(content) > EXCERPT_LIMIT else "")
        ),
    }


def score_case(
    case: dict,
    retrieved_ids: list[str],
    top_k: int,
) -> dict | None:
    if case["scope"] != "in_corpus":
        return None

    expected = set(case["expected_chunk_ids"])
    ranked_ids = retrieved_ids[:top_k]
    hits = [rank for rank, chunk_id in enumerate(ranked_ids, start=1) if chunk_id in expected]
    first_relevant_rank = hits[0] if hits else None
    return {
        "recall_at_k": len(hits) / len(expected),
        "reciprocal_rank": (
            1 / first_relevant_rank if first_relevant_rank is not None else 0.0
        ),
        "hit_at_k": bool(hits),
        "first_relevant_rank": first_relevant_rank,
    }


def aggregate_metrics(case_results: list[dict], top_k: int) -> dict:
    metrics: dict[str, dict] = {}
    for mode in MODES:
        scored: list[dict] = []
        errors = 0
        out_of_corpus_with_results = 0

        for case_result in case_results:
            mode_result = case_result["modes"][mode]
            if "error" in mode_result:
                errors += 1
                continue
            if case_result["scope"] == "out_of_corpus":
                if mode_result["results"]:
                    out_of_corpus_with_results += 1
                continue
            scored.append(mode_result["metrics"])

        metrics[mode] = {
            "in_corpus_cases_scored": len(scored),
            "in_corpus_cases_total": sum(
                result["scope"] == "in_corpus" for result in case_results
            ),
            "errors": errors,
            "recall_at_k": (
                sum(item["recall_at_k"] for item in scored) / len(scored)
                if scored
                else None
            ),
            "mrr": (
                sum(item["reciprocal_rank"] for item in scored) / len(scored)
                if scored
                else None
            ),
            "hit_rate_at_k": (
                sum(item["hit_at_k"] for item in scored) / len(scored)
                if scored
                else None
            ),
            "out_of_corpus_cases_returning_candidates": (
                out_of_corpus_with_results
            ),
        }
    return metrics


def default_output_path() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return (
        PROJECT_ROOT
        / "evaluation"
        / "runs"
        / f"retrieval_baseline_v1_{timestamp}.json"
    )


def main() -> int:
    args = parse_args()
    dataset_path = args.dataset.resolve()
    output_path = (args.output or default_output_path()).resolve()

    try:
        dataset, dataset_sha256 = load_dataset(dataset_path)
        corpus_counts, corpus_fingerprint = validate_gold_sources(dataset)
        collection_snapshot = load_collection_snapshot()
        document_snapshot = load_document_counts()
    except Exception as exc:
        print(f"Không thể chuẩn bị baseline: {type(exc).__name__}: {exc}")
        return 2

    case_results: list[dict] = []
    total_runs = len(dataset["cases"]) * len(MODES)
    completed_runs = 0

    print(f"Dataset: {dataset_path}")
    print(f"Cases: {len(dataset['cases'])} "
          f"({sum(case['scope'] == 'in_corpus' for case in dataset['cases'])} "
          f"in-corpus, "
          f"{sum(case['scope'] == 'out_of_corpus' for case in dataset['cases'])} "
          "out-of-corpus)")
    print(f"Corpus children: {corpus_counts['children']} | "
          f"Qdrant points: {collection_snapshot['points_count']}")
    print(f"Retrieval settings: top_k={args.top_k}, "
          f"candidate_k={args.candidate_k}")

    if args.validate_only:
        print("Dataset and gold chunk IDs are valid; no retrieval was run.")
        return 0

    for case in dataset["cases"]:
        expected_ids = set(case["expected_chunk_ids"])
        case_result = {
            "id": case["id"],
            "question": case["question"],
            "category": case["category"],
            "scope": case["scope"],
            "expected_chunk_ids": sorted(expected_ids),
            "expected_source": case.get("expected_source"),
            "reason": case.get("reason"),
            "modes": {},
        }

        for mode in MODES:
            started = datetime.now(timezone.utc)
            start_counter = perf_counter()
            try:
                results = search(
                    question=case["question"],
                    top_k=args.top_k,
                    mode=mode,
                    candidate_k=args.candidate_k,
                )
                elapsed = perf_counter() - start_counter
                serialized = [
                    serialize_result(result, expected_ids, case["scope"])
                    for result in results
                ]
                for rank, result in enumerate(serialized, start=1):
                    result["rank"] = rank
                retrieved_ids = [result["chunk_id"] for result in serialized]
                case_result["modes"][mode] = {
                    "started_at": started.isoformat(),
                    "elapsed_seconds": round(elapsed, 4),
                    "results": serialized,
                    "metrics": score_case(
                        case,
                        retrieved_ids,
                        args.top_k,
                    ),
                }
            except Exception as exc:
                elapsed = perf_counter() - start_counter
                message = str(exc)
                secret = os.getenv("OPENROUTER_API_KEY")
                if secret:
                    message = message.replace(secret, "[REDACTED]")
                case_result["modes"][mode] = {
                    "started_at": started.isoformat(),
                    "elapsed_seconds": round(elapsed, 4),
                    "error": {
                        "type": type(exc).__name__,
                        "message": message,
                    },
                }
            completed_runs += 1
            mode_result = case_result["modes"][mode]
            if "error" in mode_result:
                print(
                    f"[{completed_runs}/{total_runs}] {case['id']} "
                    f"{mode}: ERROR {mode_result['error']['type']}"
                )
            else:
                print(
                    f"[{completed_runs}/{total_runs}] {case['id']} {mode}: "
                    f"{len(mode_result['results'])} results in "
                    f"{mode_result['elapsed_seconds']:.2f}s"
                )

        case_results.append(case_result)

    report = {
        "report_id": "vietlaw_retrieval_baseline_run",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "id": dataset.get("dataset_id"),
            "version": dataset.get("version"),
            "path": str(dataset_path),
            "sha256": dataset_sha256,
        },
        "configuration": {
            "collection": QDRANT_COLLECTION,
            "embedding_model": EMBEDDING_MODEL,
            "embedding_dimensions": EMBEDDING_DIMENSIONS,
            "bm25_schema": BM25_SCHEMA,
            "rrf_constant": RRF_CONSTANT,
            "top_k": args.top_k,
            "candidate_k": args.candidate_k,
            "modes": list(MODES),
        },
        "corpus": {
            "counts": corpus_counts,
            "embedding_input_fingerprint_sha256": corpus_fingerprint,
            "documents": document_snapshot,
            "qdrant": collection_snapshot,
        },
        "metrics_by_mode": aggregate_metrics(case_results, args.top_k),
        "cases": case_results,
        "interpretation_limit": (
            "Retrieval metrics measure whether labeled chunks appear in the top-k. "
            "They do not evaluate legal-answer correctness, citation support, "
            "or abstention quality."
        ),
    }

    if output_path.exists():
        print(f"Không ghi đè báo cáo đã có: {output_path}")
        return 2

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\nReport: {output_path}")
    print(f"Dataset SHA256: {dataset_sha256}")
    print("Metrics:")
    for mode, values in report["metrics_by_mode"].items():
        print(
            f"  {mode}: Recall@{args.top_k}={values['recall_at_k']}, "
            f"MRR={values['mrr']}, "
            f"HitRate@{args.top_k}={values['hit_rate_at_k']}, "
            f"errors={values['errors']}"
        )

    has_errors = any(
        values["errors"] for values in report["metrics_by_mode"].values()
    )
    return 1 if has_errors else 0


if __name__ == "__main__":
    sys.exit(main())
