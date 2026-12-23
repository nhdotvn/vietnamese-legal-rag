"""Run a repeatable end-to-end evaluation of legal fact patterns."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database import engine
from app.models import LegalChunk, LegalDocument
from app.scenario_answering import SituationAnswerResult, answer_situation


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "evaluation" / "situational_eval_v1.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate scenario answers, citations, and abstention against the stored corpus."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--mode", choices=("hybrid", "vector", "keyword"), default="hybrid")
    parser.add_argument("--top-k", type=int, default=7)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--case-id", action="append", default=None, help="Run only selected case(s); may be repeated.")
    parser.add_argument("--validate-only", action="store_true")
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
    seen: set[str] = set()
    for case in cases:
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id.strip() or case_id in seen:
            raise ValueError(f"Case ID thiếu hoặc bị lặp: {case_id!r}")
        seen.add(case_id)
        if not isinstance(case.get("question"), str) or not case["question"].strip():
            raise ValueError(f"Case {case_id} thiếu question.")
        if case.get("scope") not in {"in_corpus", "out_of_corpus"}:
            raise ValueError(f"Case {case_id} có scope không hợp lệ.")
        statuses = case.get("acceptable_overall_statuses")
        if not isinstance(statuses, list) or not statuses:
            raise ValueError(f"Case {case_id} thiếu acceptable_overall_statuses.")
        if not isinstance(case.get("expected_citations"), list):
            raise ValueError(f"Case {case_id} thiếu expected_citations dạng list.")
        if case["scope"] == "out_of_corpus" and case["expected_citations"]:
            raise ValueError(f"Case ngoài corpus {case_id} không được có citation mong đợi.")
    return dataset, hashlib.sha256(raw).hexdigest()


def _normalize(value: str | None) -> str:
    return re.sub(r"\s+", " ", (value or "").strip().casefold())


def _clause_number(value: str | None) -> str:
    match = re.search(r"khoản\s+\d+", _normalize(value))
    return match.group(0) if match else _normalize(value)


def citation_coverage(expected: list[dict], actual: list[dict]) -> dict:
    """Score expected article/clause labels against validated actual citations."""
    checks = []
    for expected_item in expected:
        document_number = expected_item["document_number"]
        article = expected_item["article"]
        required_clauses = expected_item.get("clauses", [])
        matching_actual = [
            item for item in actual
            if _normalize(item.get("document_number")) == _normalize(document_number)
            and _normalize(item.get("article")) == _normalize(article)
        ]
        actual_clauses = {_clause_number(item.get("clause")) for item in matching_actual}
        missing = [clause for clause in required_clauses if _clause_number(clause) not in actual_clauses]
        checks.append({
            "document_number": document_number,
            "article": article,
            "required_clauses": required_clauses,
            "matched_clauses": [item.get("clause") for item in matching_actual],
            "missing_clauses": missing,
            "article_matched": bool(matching_actual),
        })
    total = sum(len(item.get("clauses", [])) or 1 for item in expected)
    found = total - sum(len(item["missing_clauses"]) for item in checks)
    return {
        "expected_article_count": len(expected),
        "matched_article_count": sum(item["article_matched"] for item in checks),
        "expected_clause_count": total,
        "matched_clause_count": found,
        "clause_recall": found / total if total else None,
        "checks": checks,
    }


def serialize_case_result(case: dict, result: SituationAnswerResult, elapsed: float) -> dict:
    actual_citations: list[dict] = []
    actual_evidence: list[dict] = []
    issue_results = []
    for issue in result.issues:
        answer_result = issue.result
        context = answer_result.evidence_context
        citations = [
            {
                "document": citation.document_title,
                "document_number": citation.document_number,
                "article": citation.article_label,
                "clause": citation.child_label,
                "quote_validated": bool(citation.quote),
            }
            for citation in answer_result.citations
        ]
        actual_citations.extend(citations)
        issue_results.append({
            "index": issue.index,
            "planner_question": issue.question,
            "search_query": issue.search_query,
            "search_query_variants": list(issue.search_query_variants),
            "status": answer_result.status,
            "error_code": answer_result.error_code,
            "error_type": answer_result.error_type,
            "evidence_status": answer_result.evidence_status,
            "evidence_items": len(context.items) if context else 0,
            "context_bytes_upper_bound": context.token_upper_bound if context else None,
            "context_limit_bytes": context.max_token_upper_bound if context else None,
            "omitted_evidence_count": len(context.omitted_chunk_ids) if context else None,
            "evidence_selection": [
                {**asdict(item), "chunk_id": str(item.chunk_id),
                 "document_id": str(item.document_id), "parent_id": str(item.parent_id)}
                for item in (context.selection_trace if context else ())
            ],
            "evidence_sources": [
                {
                    "chunk_id": str(item.chunk_id),
                    "document_number": item.document_number,
                    "article": item.article_label,
                    "clause": item.child_label,
                    "retrieval_rank": item.retrieval_rank,
                    "origin": item.origin,
                }
                for item in (context.items if context else ())
            ],
            "citations": citations,
            "answer": answer_result.answer,
            "prompt_tokens": answer_result.prompt_tokens,
            "completion_tokens": answer_result.completion_tokens,
        })
        if context:
            actual_evidence.extend(
                {
                    "document_number": item.document_number,
                    "article": item.article_label,
                    "clause": item.child_label,
                }
                for item in context.items
            )
    coverage = citation_coverage(case["expected_citations"], actual_citations)
    evidence_coverage = citation_coverage(case["expected_citations"], actual_evidence)
    acceptable = result.status in case["acceptable_overall_statuses"]
    if case["scope"] == "out_of_corpus":
        abstained = all(issue.result.status == "insufficient_evidence" for issue in result.issues)
        status_match = acceptable and abstained and not actual_citations
        citations_complete = not actual_citations
    else:
        status_match = acceptable
        citations_complete = coverage["clause_recall"] == 1.0
    return {
        "id": case["id"],
        "difficulty": case["difficulty"],
        "scope": case["scope"],
        "question": case["question"],
        "expected_overall_statuses": case["acceptable_overall_statuses"],
        "actual_overall_status": result.status,
        "status_match": status_match,
        "expected_citations_complete": citations_complete,
        "structural_pass": status_match and citations_complete,
        "expected_citation_coverage": coverage,
        "expected_evidence_coverage": evidence_coverage,
        "expected_behavior_notes": {
            "required_points_for_manual_review": case.get("required_points", []),
            "must_not_conclude": case.get("must_not_conclude", []),
        },
        "elapsed_seconds": round(elapsed, 3),
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "planner_error_code": result.error_code,
        "planner_error_type": result.error_type,
        "answer": result.answer,
        "issues": issue_results,
        "actual_citations": actual_citations,
        "manual_legal_review_required": True,
    }


def _aggregate(results: list[dict]) -> dict:
    by_difficulty: dict[str, dict] = {}
    for case in results:
        bucket = by_difficulty.setdefault(
            case["difficulty"],
            {
                "cases": 0,
                "status_matches": 0,
                "structural_passes": 0,
                "citation_clause_recall_sum": 0.0,
                "evidence_clause_recall_sum": 0.0,
                "citation_cases_scored": 0,
            },
        )
        bucket["cases"] += 1
        bucket["status_matches"] += int(case["status_match"])
        bucket["structural_passes"] += int(case["structural_pass"])
        recall = case["expected_citation_coverage"]["clause_recall"]
        evidence_recall = case["expected_evidence_coverage"]["clause_recall"]
        if recall is not None and case["scope"] == "in_corpus":
            bucket["citation_clause_recall_sum"] += recall
            bucket["evidence_clause_recall_sum"] += evidence_recall or 0
            bucket["citation_cases_scored"] += 1
    for bucket in by_difficulty.values():
        count = bucket.pop("citation_cases_scored")
        recall_sum = bucket.pop("citation_clause_recall_sum")
        evidence_recall_sum = bucket.pop("evidence_clause_recall_sum")
        bucket["status_match_rate"] = bucket["status_matches"] / bucket["cases"]
        bucket["structural_pass_rate"] = bucket["structural_passes"] / bucket["cases"]
        bucket["mean_expected_clause_recall"] = recall_sum / count if count else None
        bucket["mean_expected_evidence_clause_recall"] = (
            evidence_recall_sum / count if count else None
        )
    latencies = sorted(
        case["elapsed_seconds"]
        for case in results
        if isinstance(case.get("elapsed_seconds"), (int, float))
    )
    prompt_tokens = [
        case["prompt_tokens"]
        for case in results
        if isinstance(case.get("prompt_tokens"), int)
    ]
    completion_tokens = [
        case["completion_tokens"]
        for case in results
        if isinstance(case.get("completion_tokens"), int)
    ]
    percentile_95 = (
        latencies[max(0, math.ceil(len(latencies) * 0.95) - 1)]
        if latencies
        else None
    )
    return {
        "cases": len(results),
        "status_matches": sum(case["status_match"] for case in results),
        "status_match_rate": sum(case["status_match"] for case in results) / len(results) if results else None,
        "structural_passes": sum(case["structural_pass"] for case in results),
        "structural_pass_rate": sum(case["structural_pass"] for case in results) / len(results) if results else None,
        "in_corpus_cases": sum(case["scope"] == "in_corpus" for case in results),
        "out_of_corpus_cases": sum(case["scope"] == "out_of_corpus" for case in results),
        "out_of_corpus_correct_abstentions": sum(case["scope"] == "out_of_corpus" and case["status_match"] for case in results),
        "mean_in_corpus_expected_clause_recall": (
            sum(case["expected_citation_coverage"]["clause_recall"] or 0 for case in results if case["scope"] == "in_corpus")
            / max(1, sum(case["scope"] == "in_corpus" for case in results))
        ),
        "mean_in_corpus_expected_evidence_clause_recall": (
            sum(
                case["expected_evidence_coverage"]["clause_recall"] or 0
                for case in results
                if case["scope"] == "in_corpus"
            )
            / max(1, sum(case["scope"] == "in_corpus" for case in results))
        ),
        "mean_case_latency_seconds": (
            sum(latencies) / len(latencies) if latencies else None
        ),
        "p95_case_latency_seconds": percentile_95,
        "mean_prompt_tokens_per_case": (
            sum(prompt_tokens) / len(prompt_tokens) if prompt_tokens else None
        ),
        "mean_completion_tokens_per_case": (
            sum(completion_tokens) / len(completion_tokens)
            if completion_tokens
            else None
        ),
        "by_difficulty": by_difficulty,
    }


def _git_metadata() -> dict:
    git_args = [
        "git",
        "-c",
        f"safe.directory={PROJECT_ROOT.as_posix()}",
    ]
    try:
        revision = subprocess.run(
            [*git_args, "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        status = subprocess.run(
            [*git_args, "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
        return {
            "revision": revision,
            "working_tree_dirty": bool(status.strip()),
        }
    except (OSError, subprocess.SubprocessError):
        return {"revision": None, "working_tree_dirty": None}


def _source_tree_sha256() -> str:
    digest = hashlib.sha256()
    roots = (
        PROJECT_ROOT / "backend" / "app",
        PROJECT_ROOT / "backend" / "scripts",
        PROJECT_ROOT / "backend" / "tests",
    )
    files = [
        path
        for root in roots
        if root.exists()
        for path in root.rglob("*.py")
    ]
    files.extend(
        path
        for path in (
            PROJECT_ROOT / "evaluation" / "situational_eval_v1.json",
            PROJECT_ROOT / "evaluation" / "situational_dev_v1.json",
        )
        if path.exists()
    )
    for path in sorted(files):
        relative = path.relative_to(PROJECT_ROOT).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        payload = path.read_bytes()
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def default_output_path() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return PROJECT_ROOT / "evaluation" / "runs" / f"situational_eval_v1_{timestamp}.json"


def load_document_counts() -> list[dict]:
    with Session(engine) as session:
        rows = session.execute(
            select(
                LegalChunk.document_id,
                LegalDocument.title,
                LegalDocument.document_number,
                func.count(LegalChunk.id).label("child_count"),
            )
            .join(LegalDocument, LegalChunk.document_id == LegalDocument.id)
            .where(LegalChunk.parent_id.is_not(None))
            .group_by(
                LegalChunk.document_id,
                LegalDocument.title,
                LegalDocument.document_number,
            )
            .order_by(LegalDocument.title)
        ).all()
    return [
        {
            "document_id": str(document_id),
            "title": title,
            "document_number": document_number,
            "child_count": child_count,
        }
        for document_id, title, document_number, child_count in rows
    ]


def load_corpus_sha256() -> str:
    with Session(engine) as session:
        rows = session.execute(
            select(
                LegalChunk.id,
                LegalChunk.document_id,
                LegalDocument.document_number,
                LegalChunk.citation_label,
                LegalChunk.content,
            )
            .join(LegalDocument, LegalChunk.document_id == LegalDocument.id)
            .where(LegalDocument.ingestion_status == "ready")
            .order_by(
                LegalDocument.document_number,
                LegalChunk.parent_id,
                LegalChunk.sequence,
                LegalChunk.id,
            )
        ).all()
    digest = hashlib.sha256()
    for chunk_id, document_id, document_number, label, content in rows:
        payload = json.dumps(
            [
                str(chunk_id),
                str(document_id),
                document_number,
                label,
                content,
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    dataset_path = args.dataset.resolve()
    output_path = (args.output or default_output_path()).resolve()
    if output_path.exists():
        print(f"Không ghi đè báo cáo đã có: {output_path}")
        return 2
    try:
        dataset, dataset_sha256 = load_dataset(dataset_path)
        if args.case_id:
            selected = set(args.case_id)
            unknown = selected - {case["id"] for case in dataset["cases"]}
            if unknown:
                raise ValueError(f"Không tìm thấy case id: {', '.join(sorted(unknown))}")
            dataset["cases"] = [case for case in dataset["cases"] if case["id"] in selected]
    except Exception as exc:
        print(f"Không thể chuẩn bị evaluation: {type(exc).__name__}: {exc}")
        return 2
    print(f"Dataset: {dataset_path}")
    print(f"Cases: {len(dataset['cases'])}; mode={args.mode}; top_k={args.top_k}; candidate_k={args.candidate_k}")
    if args.validate_only:
        print("Dataset hợp lệ; chưa chạy retrieval hay model.")
        return 0
    try:
        documents = load_document_counts()
        corpus_sha256 = load_corpus_sha256()
    except Exception as exc:
        print(f"Không đọc được danh sách tài liệu từ PostgreSQL: {type(exc).__name__}: {exc}")
        return 2

    results = []
    for index, case in enumerate(dataset["cases"], start=1):
        started = perf_counter()
        try:
            answer = answer_situation(
                case["question"],
                mode=args.mode,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
            )
            serialized = serialize_case_result(case, answer, perf_counter() - started)
        except Exception as exc:
            message = str(exc)
            api_key = os.getenv("OPENROUTER_API_KEY")
            if api_key:
                message = message.replace(api_key, "[REDACTED]")
            serialized = {
                "id": case["id"],
                "difficulty": case["difficulty"],
                "scope": case["scope"],
                "question": case["question"],
                "status_match": False,
                "expected_citations_complete": False,
                "structural_pass": False,
                "expected_citation_coverage": citation_coverage(case["expected_citations"], []),
                "expected_evidence_coverage": citation_coverage(case["expected_citations"], []),
                "runtime_error": {"type": type(exc).__name__, "message": message},
                "elapsed_seconds": round(perf_counter() - started, 3),
                "manual_legal_review_required": True,
            }
        results.append(serialized)
        print(
            f"[{index}/{len(dataset['cases'])}] {case['id']}: "
            f"{serialized.get('actual_overall_status', 'ERROR')} | "
            f"status_match={serialized['status_match']} | "
            f"{serialized['elapsed_seconds']:.2f}s",
            flush=True,
        )

    report = {
        "report_id": "vietlaw_situational_eval_run",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {"id": dataset.get("dataset_id"), "version": dataset.get("version"), "path": str(dataset_path), "sha256": dataset_sha256},
        "configuration": {"mode": args.mode, "top_k": args.top_k, "candidate_k": args.candidate_k},
        "source_revision": _git_metadata(),
        "source_tree_sha256": _source_tree_sha256(),
        "python_version": sys.version.split()[0],
        "model": os.getenv("LLM_MODEL"),
        "corpus_documents": documents,
        "corpus_sha256": corpus_sha256,
        "metrics": _aggregate(results),
        "cases": results,
        "interpretation_limit": "Status and citation coverage are structural checks only. They do not establish legal correctness, completeness, or that each cited provision supports every claim; review required_points and must_not_conclude manually.",
    }
    if output_path.exists():
        print(f"Không ghi đè báo cáo đã có: {output_path}")
        return 2
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {output_path}")
    print(
        f"Status match: {report['metrics']['status_matches']}/{report['metrics']['cases']}; "
        f"structural pass: {report['metrics']['structural_passes']}/{report['metrics']['cases']}; "
        f"mean expected citation clause recall="
        f"{report['metrics']['mean_in_corpus_expected_clause_recall']:.3f}"
    )
    return 1 if any("runtime_error" in case for case in results) else 0


if __name__ == "__main__":
    sys.exit(main())
