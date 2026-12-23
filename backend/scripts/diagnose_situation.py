"""Inspect production scenario evidence; optionally test the answer stage.

Database operations are SELECTs. Planner and query embeddings call the provider
and may cost money. --with-answer also calls generation/support verification.
Reports omit credentials and raw evidence; optional answers stay in local reports.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def diagnose(situation: str, *, with_answer: bool = False) -> dict:
    from app.observability import bind_context, deadline
    from app.scenario_answering import (
        MAX_SCENARIO_LENGTH,
        _parse_issue_plan,
        _provider_settings,
        _request_issue_plan,
        retrieve_issue_evidence,
    )

    if not situation.strip() or len(situation) > MAX_SCENARIO_LENGTH:
        raise ValueError("invalid_situation_length")
    model, api_key, base_url = _provider_settings()
    if not model or not api_key or not base_url:
        raise ValueError("provider_not_configured")
    issues = []
    with deadline(180):
        plan = _request_issue_plan(
            situation.strip(), model=model, api_key=api_key, base_url=base_url,
        )
        for index, planned in enumerate(_parse_issue_plan(plan), start=1):
            with bind_context(issue_index=index):
                retrieval_query, variants, context = retrieve_issue_evidence(planned, situation=situation)
            candidates = [asdict(item) for item in context.selection_trace]
            issue = {
                "index": index,
                "planner_question_sha256": hashlib.sha256(planned.question.encode("utf-8")).hexdigest(),
                "retrieval_query_sha256": hashlib.sha256(retrieval_query.encode("utf-8")).hexdigest(),
                "query_variant_count": len(variants),
                "evidence_status": context.status,
                "context_bytes": context.token_upper_bound,
                "context_limit_bytes": context.max_token_upper_bound,
                "selected_count": len(context.items),
                "omitted_count": len(context.omitted_chunk_ids),
                "candidate_count": len(candidates),
                "candidate_text_bytes": sum(item["text_bytes"] for item in candidates),
                "candidate_metadata_bytes": sum(
                    item["rendered_bytes"] - item["text_bytes"] for item in candidates
                ),
                "candidates": candidates,
            }
            if with_answer:
                from app.answering import answer_from_context
                # Use the exact evidence object just measured, without planning
                # or retrieving again between diagnostics and generation.
                question = (
                    f"Tình huống do người dùng nêu: {situation.strip()}\n"
                    f"Vấn đề pháp lý cần trả lời riêng: {planned.question}\n"
                    f"Truy vấn tra cứu: {retrieval_query}"
                )
                with bind_context(issue_index=index):
                    result = answer_from_context(question, context, scenario=True)
                issue["answer_result"] = {
                    "status": result.status,
                    "evidence_status": result.evidence_status,
                    "error_code": result.error_code,
                    "error_type": result.error_type,
                    "model": result.model,
                    "answer": result.answer,
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "citations": [
                        {"chunk_id": str(c.chunk_id), "article": c.article_label,
                         "clause": c.child_label, "document_number": c.document_number}
                        for c in result.citations
                    ],
                }
            issues.append(issue)
    return {
        "schema_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "question_sha256": hashlib.sha256(situation.encode("utf-8")).hexdigest(),
        "model": model,
        "retrieval": {"mode": "hybrid", "top_k": 7, "candidate_k": 20},
        "evidence_format": "grouped_json_v1",
        "budget_scope": "serialized_evidence_only",
        "answer_stage_requested": with_answer,
        "policy_changed": False,
        "issues": issues,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--question-file", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--with-answer", action="store_true", help="Also run generation/verification on the measured context (calls the model provider).")
    args = parser.parse_args()
    if not args.env_file.is_file() or not args.question_file.is_file():
        parser.error("env-file/question-file must exist")
    root = Path(__file__).resolve().parents[2]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or root / "evaluation" / "runs" / f"context_diagnostic_{stamp}.json"
    if output.exists():
        parser.error("output already exists; choose a new report path")

    # Load the selected cloud configuration before importing app modules, whose
    # defaults load the repo .env. This never prints or rewrites credentials.
    from dotenv import dotenv_values, load_dotenv
    values = dotenv_values(args.env_file, interpolate=False)
    required = ("DATABASE_URL", "QDRANT_URL", "QDRANT_API_KEY", "OPENROUTER_API_KEY", "LLM_MODEL")
    missing = [key for key in required if not (values.get(key) or "").strip()]
    if missing:
        parser.error("missing configuration in env-file: " + ", ".join(missing))
    load_dotenv(args.env_file, override=True, interpolate=False)
    from app.observability import configure, event, flush
    configure()
    try:
        report = diagnose(
            args.question_file.read_text(encoding="utf-8-sig"), with_answer=args.with_answer,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, default=str)
        print(f"Report: {output}")
        for issue in report["issues"]:
            print(
                f"Issue {issue['index']}: {issue['evidence_status']} | "
                f"{issue['context_bytes']}/{issue['context_limit_bytes']} bytes | "
                f"selected={issue['selected_count']} omitted={issue['omitted_count']}"
            )
    except Exception as exc:
        event("diagnostic.failed", exception_type=type(exc).__name__)
        raise SystemExit(1) from None
    finally:
        flush(1000)


if __name__ == "__main__":
    main()
