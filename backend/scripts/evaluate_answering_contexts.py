"""Private fixed-context generation/verifier replay. No retrieval or DB writes.

Raw drafts and verifier outputs go only to the selected local artifact directory.
The wrappers call the real production functions, without changing their policy.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID

from scripts.evaluate_retrieval_evidence import digest, safe_provider_error, write_json

ROOT = Path(__file__).resolve().parents[2]


def context_from_snapshot(snapshot):
    from app.evidence import EvidenceContext, EvidenceItem, _render
    items = []
    for row in snapshot["items"]:
        data = dict(row)
        for key in ("chunk_id", "parent_id", "document_id"):
            data[key] = UUID(data[key])
        items.append(EvidenceItem(**data))
    rendered = _render(items)
    size = len(rendered.encode("utf-8"))
    if size != snapshot["bytes"]:
        raise ValueError("frozen_context_size_mismatch")
    return EvidenceContext(items=tuple(items), rendered_text=rendered,
                           token_upper_bound=size, max_token_upper_bound=snapshot["limit_bytes"],
                           requested_articles=(), omitted_chunk_ids=(), status=snapshot["status"],
                           scope_note=snapshot.get("scope_note"))


def serialize_answer(result):
    return {key: value for key, value in asdict(result).items() if key != "evidence_context"}


@contextmanager
def capture_answer_pipeline():
    """Process-local diagnostic only; never monkeypatch the server process."""
    from app import answering
    records = []
    functions = ("_request_completion", "_validate_completion",
                 "_request_support_verification", "_validate_support_completion")
    def wrapper(name, original):
        def call(*args, **kwargs):
            row = {"function": name, "started_at": datetime.now(timezone.utc).isoformat()}
            if name == "_request_completion":
                row.update(question=args[0], system_prompt_sha256=digest(kwargs.get("system_prompt", "")))
            if name == "_request_support_verification":
                row.update(question=args[0], canonical_answer=serialize_answer(args[1]),
                           max_tokens=kwargs.get("max_tokens", 400))
            records.append(row)
            started = perf_counter()
            try:
                result = original(*args, **kwargs)
            except Exception as exc:
                row["error"] = safe_provider_error(exc)
                raise
            else:
                if name.startswith("_request_"):
                    row["response"] = {"choices": [
                        {"finish_reason": getattr(choice, "finish_reason", None),
                         "content": getattr(choice.message, "content", None)}
                        for choice in (getattr(result, "choices", None) or [])],
                        "usage": {key: getattr(getattr(result, "usage", None), key, None)
                                  for key in ("prompt_tokens", "completion_tokens")}}
                elif name == "_validate_completion":
                    row["canonical_answer"] = serialize_answer(result)
                else:
                    row["decision"] = asdict(result)
                return result
            finally:
                row["elapsed_seconds"] = perf_counter() - started
        return call
    with ExitStack() as stack:
        for name in functions:
            stack.enter_context(patch.object(answering, name, wrapper(name, getattr(answering, name))))
        yield records


def run_case(case, snapshot):
    from app.answering import answer_from_context
    from app.observability import deadline
    context = context_from_snapshot(snapshot)
    question = (f"Tình huống do người dùng nêu: {case['question']}\n"
                f"Vấn đề pháp lý cần trả lời riêng: {case['issue']}\n"
                f"Truy vấn tra cứu: {case['query']}")
    stages = []
    started = perf_counter()
    with capture_answer_pipeline() as trace:
        try:
            with deadline(180):
                result = answer_from_context(question, context, scenario=True, on_progress=stages.append)
            final = serialize_answer(result)
        except Exception as exc:
            final = {"status": "exception", "error": safe_provider_error(exc)}
    errors = [row["error"] for row in trace if "error" in row]
    prompts, completions = [], []
    for row in trace:
        if "response" in row:
            prompts.append(row["response"]["usage"]["prompt_tokens"])
            completions.append(row["response"]["usage"]["completion_tokens"])
    return {"id": case["id"], "question": case["question"], "context_sha256": digest(snapshot),
            "question_sha256": digest(question), "expected_statuses": case["expected_statuses"],
            "status_matches": final["status"] in case["expected_statuses"],
            "elapsed_seconds": perf_counter() - started, "stages": stages, "trace": trace,
            "result": final, "provider_errors": errors,
            "usage": {"known_tokens": sum(v for v in prompts + completions if v is not None),
                      "unknown": bool(errors) or any(v is None for v in prompts + completions)}}


def run_verifier_case(case, snapshot):
    from app import answering
    from app.observability import deadline
    context = context_from_snapshot(snapshot)
    completion = SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
        message=SimpleNamespace(content=json.dumps({"status": case.get("answer_status", "answered"), "answer": case["draft"],
            "citations": [{"chunk_id": key} for key in case["citation_ids"]],
            "clarification_codes": case.get("clarification_codes", [])})))], usage=None)
    draft = answering._validate_completion(completion, context, os.environ["LLM_MODEL"])
    if draft.status not in {"answered", "needs_clarification"}:
        raise ValueError("invalid_fixed_draft")
    started = perf_counter()
    with capture_answer_pipeline() as trace:
        with deadline(180):
            try:
                decision = None
                for budget in (400, 4000):
                    response = answering._request_support_verification(case["question"], draft, context,
                        model=os.environ["LLM_MODEL"], api_key=os.environ["OPENROUTER_API_KEY"],
                        base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"), max_tokens=budget)
                    decision = answering._validate_support_completion(response, context=context)
                    if decision.error_code != "support_truncated_completion":
                        break
                final = {"status": "verified" if decision.supported is not None else "invalid_model_output",
                         "supported": decision.supported, "decision": asdict(decision)}
            except Exception as exc:
                final = {"status": "exception", "error": safe_provider_error(exc)}
    return {"id": case["id"], "context_sha256": digest(snapshot), "draft_sha256": digest(case["draft"]),
            "expected_supported": case["expected_supported"],
            "status_matches": final.get("supported") is case["expected_supported"],
            "elapsed_seconds": perf_counter() - started, "trace": trace, "result": final,
            "provider_errors": [row["error"] for row in trace if "error" in row]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case-id", action="append")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--verifier-only", action="store_true", help="Replay fixed drafts instead of generating answers.")
    args = parser.parse_args()
    if args.output.exists() or not 1 <= args.repeats <= 3:
        parser.error("output_must_be_new_and_repeats_1_to_3")
    from dotenv import dotenv_values, load_dotenv
    values = dotenv_values(args.env_file, interpolate=False)
    if any(not values.get(key) for key in ("OPENROUTER_API_KEY", "LLM_MODEL")):
        parser.error("missing_provider_configuration")
    load_dotenv(args.env_file, override=True, interpolate=False)
    os.environ["OTEL_SDK_DISABLED"] = "true"
    from scripts.evaluate_situations import _source_tree_sha256, _git_metadata
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    snapshots = json.loads(args.snapshot.read_text(encoding="utf-8"))
    if dataset["snapshot_sha256"] != digest(snapshots):
        parser.error("snapshot_hash_mismatch")
    cases = [case for case in dataset["cases"] if not args.case_id or case["id"] in args.case_id]
    if not cases:
        parser.error("no_cases")
    for case in cases:
        context_from_snapshot(snapshots["contexts"][case["context"]])
    args.output.mkdir(parents=True)
    manifest = {"started_at": datetime.now(timezone.utc).isoformat(), "source": _git_metadata(),
                "source_sha256": _source_tree_sha256(), "dataset_sha256": digest(dataset),
                "snapshot_sha256": digest(snapshots), "model": os.environ["LLM_MODEL"],
                "planned_runs": len(cases) * args.repeats, "results": []}
    write_json(args.output / "manifest.json", manifest)
    if args.validate_only:
        print(f"Validated {len(cases)} frozen cases; no model calls")
        return 0
    for case in cases:
        for repeat in range(1, args.repeats + 1):
            run = run_verifier_case if args.verifier_only else run_case
            result = run(case, snapshots["contexts"][case["context"]])
            filename = f"{case['id']}_{repeat}.json"
            write_json(args.output / filename, result)
            manifest["results"].append({"file": filename, "id": case["id"],
                                        "status": result["result"]["status"],
                                        "status_matches": result["status_matches"]})
            write_json(args.output / "manifest.json", manifest)
            print(f"{filename}: {result['result']['status']} expected={result['status_matches']}", flush=True)
            if any(error.get("status_code") in {401, 402, 403} for error in result["provider_errors"]):
                manifest["stopped_reason"] = "provider_access_or_limit"
                break
        if manifest.get("stopped_reason"):
            break
    manifest["source_unchanged"] = _source_tree_sha256() == manifest["source_sha256"]
    manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
    write_json(args.output / "manifest.json", manifest)
    return int(bool(manifest.get("stopped_reason")) or not manifest["source_unchanged"])


if __name__ == "__main__":
    raise SystemExit(main())
