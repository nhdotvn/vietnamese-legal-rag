"""Read-only corpus inventory and paired retrieval/evidence evaluation.

Only local artifacts are written. No generation, verification, ingestion or
database/index mutations. Live mode bills planner/embedding/reranker calls.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from time import perf_counter
from uuid import UUID


ROOT = Path(__file__).resolve().parents[2]


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     default=str, separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def safe_provider_error(exc):
    body = getattr(exc, "body", {})
    error = body.get("error", body) if isinstance(body, dict) else {}
    message = str(error.get("message", "")) if isinstance(error, dict) else ""
    for name, secret in os.environ.items():
        if any(word in name.upper() for word in ("KEY", "PASSWORD", "TOKEN", "SECRET")) and len(secret) > 8:
            message = message.replace(secret, "[redacted]")
    message = re.sub(r"https?://\S+", "[provider-url]", message)
    code = error.get("code") if isinstance(error, dict) else None
    return {"error_type": type(exc).__name__, "status_code": getattr(exc, "status_code", None),
            "provider_code": code if isinstance(code, (int, str)) else None,
            "provider_message": message[:700]}


def evaluation_tasks(cases, paths, repeats, previous=None):
    if previous is None:
        return [{"id": case["id"], "planned": planned, "repeat": repeat,
                 "file": f"{case['id']}_{'planned' if planned else 'fixed'}_{repeat}.json"}
                for case in cases for planned in paths for repeat in range(1, repeats + 1)]
    successes = {row["file"] for row in previous["results"] if "metrics" in row and "error_type" not in row}
    tasks = previous.get("tasks")
    if tasks is None:  # Original reports predate fail-fast task manifests.
        tasks = [{"id": row["id"], "planned": row["path"] == "planner_retrieval",
                  "repeat": int(Path(row["file"]).stem.rsplit("_", 1)[1]), "file": row["file"]}
                 for row in previous["results"]]
    allowed = {case["id"] for case in cases}
    return [task for task in tasks if task["file"] not in successes and task["id"] in allowed]


def fatal_provider_failure(result):
    if result.get("provider_error", {}).get("status_code") in {401, 402, 403}:
        return True
    return any(event.get("exception_type") in {"PermissionDeniedError", "AuthenticationError"}
               for issue in result.get("issues", []) for event in issue["trace"])


def corpus_snapshot():
    from sqlalchemy import select, text
    from sqlalchemy.orm import Session
    from app.database import engine
    from app.models import LegalChunk, LegalDocument
    with Session(engine) as session:
        session.execute(text("SET TRANSACTION READ ONLY"))
        documents = [{key: getattr(doc, key) for key in (
            "id", "title", "document_number", "source_filename", "source_sha256",
            "ingestion_status", "promulgated_at", "effective_from", "effective_to",
        )} for doc in session.scalars(select(LegalDocument).order_by(LegalDocument.id))]
        chunks = [{key: getattr(chunk, key) for key in (
            "id", "document_id", "parent_id", "sequence", "citation_label",
            "page_start", "page_end", "content",
        )} for chunk in session.scalars(select(LegalChunk).order_by(LegalChunk.id))]
    material = json.loads(json.dumps({"documents": documents, "chunks": chunks}, default=str))
    return {**material, "sha256": digest(material)}


def index_snapshot():
    from app.vector_store import QDRANT_COLLECTION, get_qdrant_client
    client = get_qdrant_client()
    try:
        info = client.get_collection(QDRANT_COLLECTION)
    finally:
        client.close()
    return {"collection": QDRANT_COLLECTION, "points_count": info.points_count,
            "status": str(info.status), "payload_indexes": sorted(info.payload_schema),
            "sparse_vectors": sorted((info.config.params.sparse_vectors or {}))}


def validate_dataset(dataset, snapshot):
    if dataset.get("corpus_sha256") != snapshot["sha256"]:
        raise ValueError("corpus_hash_mismatch")
    children = {row["id"]: row for row in snapshot["chunks"] if row["parent_id"]}
    ready = {doc["id"] for doc in snapshot["documents"] if doc["ingestion_status"] == "ready"}
    if not dataset.get("cases"):
        raise ValueError("empty_cases")
    ids = set()
    for case in dataset["cases"]:
        if case["id"] in ids or case["split"] not in {"dev", "holdout"}:
            raise ValueError("invalid_case_id_or_split")
        ids.add(case["id"])
        if case["scope"] not in {"in_corpus", "out_of_corpus", "mixed"}:
            raise ValueError("invalid_scope")
        if not case.get("question", "").strip() or not case.get("issues"):
            raise ValueError("missing_question_or_issues")
        if not 1 <= len(case["issues"]) <= 3:
            raise ValueError("invalid_issue_count")
        for issue in case["issues"]:
            gold = issue["expected_sources"]
            if len({source["chunk_id"] for source in gold}) != len(gold):
                raise ValueError("duplicate_gold")
            if case["scope"] == "in_corpus" and not gold:
                raise ValueError("missing_gold")
            if case["scope"] == "out_of_corpus" and gold:
                raise ValueError("outside_case_has_gold")
            for source in gold:
                row = children.get(source["chunk_id"])
                if not row or row["document_id"] not in ready:
                    raise ValueError("gold_not_ready_child")
                if (source["document_id"] != row["document_id"]
                        or source["label"] != row["citation_label"]
                        or source["text_sha256"] != hashlib.sha256(row["content"].encode()).hexdigest()):
                    raise ValueError("gold_source_mismatch")


def coverage(expected, ranked):
    expected = set(expected)
    ids = list(dict.fromkeys(str(item) for item in ranked))
    found = expected.intersection(ids)
    return {"expected_count": len(expected), "found_count": len(found),
            "recall": len(found) / len(expected) if expected else None,
            "reciprocal_rank": next((1 / rank for rank, key in enumerate(ids, 1)
                                     if key in expected), 0.0) if expected else None,
            "missing_ids": sorted(expected - found),
            "all_required_present": expected <= set(ids) if expected else None}


def evidence_report(context):
    return {"status": context.status, "bytes": context.token_upper_bound,
            "limit_bytes": context.max_token_upper_bound,
            "items": [asdict(item) for item in context.items],
            "selection_trace": [asdict(item) for item in context.selection_trace]}


def retrieve_pair(planned, question):
    from app.hybrid_retrieval import SearchResult
    from app.evidence import build_evidence_context
    from app.retrieval_trace import capture_retrieval_trace
    from app.scenario_answering import retrieve_issue_evidence
    started = perf_counter()
    with capture_retrieval_trace() as trace:
        try:
            query, variants, enabled_context = retrieve_issue_evidence(planned, situation=question)
        except Exception as exc:
            exc.evaluation_trace = trace
            raise
    on_elapsed = perf_counter() - started
    pool_event = next((row for row in trace if row["stage"] == "pool"), None)
    if pool_event:
        pool = []
        for row in pool_event["candidates"]:
            data = {key: value for key, value in row.items() if key != "rank"}
            for key in ("chunk_id", "parent_id"):
                data[key] = UUID(str(data[key]))
            pool.append(SearchResult(**data))
        off_started = perf_counter()
        disabled_context = build_evidence_context(query, pool[:7],
            expand_retrieved_article_siblings=True, max_sibling_articles=1)
        off_evidence_seconds = perf_counter() - off_started
        disabled_ids = [str(item.chunk_id) for item in pool[:7]]
    else:
        # Direct article lookup bypasses search/reranker in production.
        disabled_context, disabled_ids, off_evidence_seconds = enabled_context, [], 0.0
    enabled_ids = [str(row["chunk_id"]) for event in trace if event["stage"] == "selected"
                   for row in event["candidates"]]
    return {"planned": asdict(planned), "query": query, "variants": variants,
            "trace": trace, "direct_article_lookup": pool_event is None,
            "on_pipeline_seconds": on_elapsed,
            "elapsed_seconds_including_off_evidence": perf_counter() - started,
            "off_evidence_seconds": off_evidence_seconds,
            "off": {"hit_ids": disabled_ids, "evidence": evidence_report(disabled_context)},
            "on": {"hit_ids": enabled_ids, "evidence": evidence_report(enabled_context)}}


def stage_ids(issues, stage):
    result = []
    for issue in issues:
        for event in issue["trace"]:
            if event["stage"] == stage:
                result.extend(str(item["chunk_id"]) for item in event.get("candidates", []))
    return list(dict.fromkeys(result))


def case_metrics(case, issues):
    gold = {source["chunk_id"] for issue in case["issues"] for source in issue["expected_sources"]}
    result = {stage: coverage(gold, stage_ids(issues, stage))
              for stage in ("fusion", "pool", "rerank_input", "rerank_order")}
    if all(issue["direct_article_lookup"] for issue in issues):
        result = {stage: {"not_applicable": "direct_article_lookup"} for stage in result}
    result["rank_scope"] = "concatenated_issue_rankings; case recall is union across issues"
    for mode in ("off", "on"):
        selected = [str(item["chunk_id"]) for issue in issues for item in issue[mode]["evidence"]["items"]]
        # Partial contexts are blocked by the production answer gate.
        usable = [str(item["chunk_id"]) for issue in issues
                  if issue[mode]["evidence"]["status"] == "ready"
                  for item in issue[mode]["evidence"]["items"]]
        result[mode] = {"retrieval_top7_per_issue_union": coverage(gold, [key for issue in issues for key in issue[mode]["hit_ids"]]),
                        "selected_evidence": coverage(gold, selected),
                        "usable_evidence": coverage(gold, usable),
                        "statuses": [issue[mode]["evidence"]["status"] for issue in issues],
                        "overflow_issues": sum(issue[mode]["evidence"]["status"] in {"context_limit_reached", "partial_context_limit"} for issue in issues),
                        "outside_has_usable_evidence": bool(usable) if not gold else None}
    return result


def explain_missing(case, issues, metrics):
    """Locate the first observable loss; does not assert legal correctness."""
    sources = {source["chunk_id"]: source for issue in case["issues"] for source in issue["expected_sources"]}
    explanations = []
    for key in metrics["on"]["usable_evidence"]["missing_ids"]:
        source = sources[key]
        selected = [issue for issue in issues if any(str(item["chunk_id"]) == key for item in issue["on"]["evidence"]["items"])]
        pool_ids = stage_ids(issues, "pool")
        input_ids = stage_ids(issues, "rerank_input")
        events = [event for issue in issues for event in issue["trace"]]
        scores = [event["scores"][key] for event in events if key in event.get("scores", {})]
        omissions = [row for issue in issues for row in issue["on"]["evidence"]["selection_trace"]
                     if str(row["chunk_id"]) == key and not row["selected"]]
        if selected:
            reason = "evidence_gate_blocked"
        elif omissions:
            reason = "evidence_selection_omitted"
        elif all(issue["direct_article_lookup"] for issue in issues):
            reason = "direct_article_resolution"
        elif key not in pool_ids:
            reason = "absent_from_retrieval_pool"
        elif key not in input_ids and any(event.get("outcome") == "fallback" for event in events):
            reason = "fallback_top_k"
        elif key not in input_ids:
            reason = "rerank_input_cap_or_budget"
        elif scores and all(event["scores"][key] < event.get("threshold", 2) for event in events if key in event.get("scores", {})):
            reason = "rerank_score_below_threshold"
        elif key not in [str(row) for issue in issues for row in issue["on"]["hit_ids"]]:
            reason = "rerank_or_fallback_top_k"
        else:
            reason = "evidence_expansion_or_hydration"
        explanations.append({"chunk_id": key, "label": source["label"], "first_observed_loss": reason,
                             "rerank_scores": scores, "evidence_statuses": [issue["on"]["evidence"]["status"] for issue in selected],
                             "selection_reasons": [row["reason"] for row in omissions]})
    return explanations


def run_case(case, planned_mode):
    from app.observability import deadline
    from app.scenario_answering import PlannedIssue, _request_issue_plan, _parse_issue_plan, _provider_settings
    started = perf_counter()
    plan_usage = None
    with deadline(180):
        if planned_mode:
            model, key, url = _provider_settings()
            completion = _request_issue_plan(case["question"], model=model, api_key=key, base_url=url)
            plan = _parse_issue_plan(completion)
            usage = getattr(completion, "usage", None)
            plan_usage = {name: getattr(usage, name, None) for name in ("prompt_tokens", "completion_tokens")}
        else:
            plan = tuple(PlannedIssue(issue["question"], issue["search_query"], tuple(issue.get("variants", [])))
                         for issue in case["issues"])
        issues = [retrieve_pair(issue, case["question"]) for issue in plan]
        if not planned_mode:
            for issue, expected_issue in zip(issues, case["issues"], strict=True):
                gold = [source["chunk_id"] for source in expected_issue["expected_sources"]]
                issue["expected_source_ids"] = gold
                issue["fixed_issue_metrics"] = {}
                for mode in ("off", "on"):
                    evidence = issue[mode]["evidence"]
                    usable = [str(row["chunk_id"]) for row in evidence["items"]] if evidence["status"] == "ready" else []
                    issue["fixed_issue_metrics"][mode] = {
                        "usable_evidence": coverage(gold, usable),
                        "outside_has_usable_evidence": bool(usable) if not gold else None,
                    }
    metrics = case_metrics(case, issues)
    usage_events = [event for issue in issues for event in issue["trace"]
                    if event["stage"] in {"embedding_usage", "rerank_usage"}]
    rerank_events = [event for issue in issues for event in issue["trace"] if event["stage"] == "rerank"]
    token_values = [event.get("prompt_tokens") for event in usage_events]
    token_values += [event.get("completion_tokens") for event in usage_events if event["stage"] == "rerank_usage"]
    if plan_usage is not None:
        token_values.extend(plan_usage.values())
    usage = {"known_tokens": sum(value for value in token_values if value is not None),
             "unknown_usage": any(value is None for value in token_values)
             or any(event.get("error_code") == "rerank_provider_error" for event in rerank_events),
             "fallback_count": sum(event.get("outcome") == "fallback" for event in rerank_events)}
    return {"id": case["id"], "split": case["split"], "scope": case["scope"],
            "path": "planner_retrieval" if planned_mode else "fixed_queries",
            "question": case["question"], "planner_usage": plan_usage,
            "elapsed_seconds": perf_counter() - started, "issues": issues,
            "metrics": metrics, "usage": usage,
            "missing_source_analysis": explain_missing(case, issues, metrics)}


def summarize(results):
    groups = []
    for split in ("dev", "holdout"):
        for path in ("fixed_queries", "planner_retrieval"):
            rows = [row for row in results if row["split"] == split and row["path"] == path]
            if not rows:
                continue
            valid = [row for row in rows if "metrics" in row and "error_type" not in row]
            group = {"split": split, "path": path, "runs": len(rows), "errors": len(rows) - len(valid)}
            for mode in ("off", "on"):
                gold = [row["metrics"][mode]["usable_evidence"] for row in valid
                        if row["metrics"][mode]["usable_evidence"]["expected_count"]]
                outside = [row["metrics"][mode] for row in valid if row["scope"] == "out_of_corpus"]
                group[mode] = {"gold_runs": len(gold),
                               "all_required_usable": sum(row["all_required_present"] for row in gold),
                               "macro_usable_recall": sum(row["recall"] for row in gold) / len(gold) if gold else None,
                               "outside_runs": len(outside),
                               "outside_usable_evidence": sum(row["outside_has_usable_evidence"] for row in outside),
                               "overflow_issues": sum(row["metrics"][mode]["overflow_issues"] for row in valid)}
            group["known_tokens"] = sum(row["usage"]["known_tokens"] for row in valid)
            group["unknown_usage_runs"] = sum(row["usage"]["unknown_usage"] for row in valid)
            group["fallbacks"] = sum(row["usage"]["fallback_count"] for row in valid)
            groups.append(group)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--split", choices=("all", "dev", "holdout"), default="all")
    parser.add_argument("--path", choices=("both", "fixed", "planned"), default="both")
    parser.add_argument("--case-id", action="append")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--retry-from", type=Path, help="Prior manifest: retry only failed/unattempted tasks, preserving repeat IDs.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output_exists")
    if not 1 <= args.repeats <= 3:
        parser.error("repeats_must_be_1_to_3")
    # Explicit config only; never print values or read credential markdown.
    from dotenv import dotenv_values, load_dotenv
    values = dotenv_values(args.env_file, interpolate=False)
    required = ("DATABASE_URL", "QDRANT_URL", "QDRANT_API_KEY", "OPENROUTER_API_KEY", "LLM_MODEL")
    if any(not values.get(key) for key in required):
        parser.error("missing_required_configuration")
    load_dotenv(args.env_file, override=True, interpolate=False)
    # No telemetry export of local evaluation artifacts.
    os.environ["OTEL_SDK_DISABLED"] = "true"
    from scripts.evaluate_situations import _git_metadata, _source_tree_sha256
    args.output.mkdir(parents=True)
    try:
        snapshot = corpus_snapshot()
        write_json(args.output / "corpus.json", snapshot)
        index = index_snapshot()
        write_json(args.output / "index.json", index)
        if args.snapshot_only:
            print(f"Snapshot: documents={len(snapshot['documents'])} children={sum(bool(c['parent_id']) for c in snapshot['chunks'])}")
            return 0
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        validate_dataset(dataset, snapshot)
        cases = [case for case in dataset["cases"] if (args.split == "all" or case["split"] == args.split)
                 and (not args.case_id or case["id"] in args.case_id)]
        if not cases:
            raise ValueError("no_selected_cases")
        from app.tei import MODEL as tei_model
        manifest = {"schema_version": 1, "started_at": datetime.now(timezone.utc).isoformat(),
                    "source": _git_metadata(), "source_sha256": _source_tree_sha256(),
                    "dataset_sha256": digest(dataset), "corpus_sha256": snapshot["sha256"],
                    "model": os.environ["LLM_MODEL"],
                    "reranker_model": tei_model if os.getenv("RERANKER_BACKEND", "tei") == "tei" else os.getenv("RERANKER_MODEL") or os.environ["LLM_MODEL"],
                    "config": {key: os.getenv(key, default) for key, default in (
                        ("RETRIEVAL_RERANKER_ENABLED", "true"), ("RETRIEVAL_RERANKER_CANDIDATES", "20"),
                        ("RETRIEVAL_RERANKER_MAX_BYTES", "48000"), ("EMBEDDING_MODEL", "openai/text-embedding-3-small"),
                        ("EMBEDDING_DIMENSIONS", "1536"))},
                    "retrieval": {"top_k": 7, "candidate_k": 20, "evidence_budget_bytes": 12000},
                    "index": index, "generation_requested": False,
                    "usage_note": "planner, reranker and embedding tokens recorded when provider supplies usage; missing usage remains unknown; billing not measured",
                    "results": []}
        previous = json.loads(args.retry_from.read_text(encoding="utf-8")) if args.retry_from else None
        if previous:
            for key in ("dataset_sha256", "corpus_sha256", "model", "reranker_model", "config", "retrieval"):
                if previous.get(key) != manifest[key]:
                    raise ValueError("retry_provenance_mismatch")
            manifest["retry_from"] = str(args.retry_from)
            manifest["parent_source_sha256"] = previous["source_sha256"]
        paths = [False, True] if args.path == "both" else [args.path == "planned"]
        tasks = evaluation_tasks(cases, paths, args.repeats, previous)
        if not tasks:
            raise ValueError("no_pending_tasks")
        manifest["tasks"] = tasks
        write_json(args.output / "manifest.json", manifest)
        if args.validate_only:
            print(f"Validated: {len(cases)} cases")
            return 0
        if os.getenv("RETRIEVAL_RERANKER_ENABLED", "true").lower() != "true":
            raise ValueError("enable_reranker_for_paired_evaluation")
        results = []
        cases_by_id = {case["id"]: case for case in cases}
        for task in tasks:
            case, planned, name = cases_by_id[task["id"]], task["planned"], task["file"]
            try:
                result = run_case(case, planned)
            except Exception as exc:
                result = {"id": case["id"], "split": case["split"], "scope": case["scope"],
                          "path": "planner_retrieval" if planned else "fixed_queries",
                          "error_type": type(exc).__name__, "provider_error": safe_provider_error(exc),
                          "partial_trace": getattr(exc, "evaluation_trace", []),
                          "usage_complete": False}
            if fatal_provider_failure(result) and "error_type" not in result:
                result["error_type"] = "ProviderAccessFallback"
                result["provider_error"] = {"status_code": 403,
                                            "provider_message": "Reranker access denied; see private trace. Paired run incomplete."}
            write_json(args.output / name, result)
            results.append(result)
            manifest["results"].append({"file": name, **{key: result[key] for key in ("id", "split", "path", "metrics", "error_type", "provider_error") if key in result}})
            write_json(args.output / "manifest.json", manifest)
            status = result.get("metrics", {}).get("on", {}).get("usable_evidence", {}).get("recall")
            print(f"{name}: recall={status} error={result.get('error_type', 'none')}", flush=True)
            if fatal_provider_failure(result):
                manifest["stopped_reason"] = "provider_access_or_limit"
                break
        manifest["corpus_unchanged"] = corpus_snapshot()["sha256"] == snapshot["sha256"]
        manifest["source_unchanged"] = _source_tree_sha256() == manifest["source_sha256"]
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        manifest["pending_tasks"] = evaluation_tasks(cases, paths, args.repeats, manifest)
        write_json(args.output / "manifest.json", manifest)
        write_json(args.output / "summary.json", summarize(results))
        return int(bool(manifest["pending_tasks"]) or bool(manifest.get("stopped_reason"))
                   or not manifest["corpus_unchanged"] or not manifest["source_unchanged"])
    except Exception as exc:
        write_json(args.output / "failure.json", safe_provider_error(exc))
        print(f"Evaluation failed: {type(exc).__name__}; no credentials printed", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
