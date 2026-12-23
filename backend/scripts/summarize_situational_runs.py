"""Create a concise, CV-friendly summary from frozen scenario evaluation runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize comparable situational evaluation JSON reports."
    )
    parser.add_argument(
        "--run",
        action="append",
        type=Path,
        required=True,
        help="Evaluation report path; repeat for multiple independent runs.",
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _load_reports(paths: list[Path]) -> list[dict]:
    reports = []
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(report.get("cases"), list) or not report["cases"]:
            raise ValueError(f"Report không có cases hợp lệ: {path}")
        reports.append(report)

    first_dataset = reports[0].get("dataset", {})
    first_configuration = reports[0].get("configuration", {})
    first_model = reports[0].get("model")
    first_source_sha256 = reports[0].get("source_tree_sha256")
    first_corpus_sha256 = reports[0].get("corpus_sha256")
    for report in reports[1:]:
        if report.get("dataset", {}).get("sha256") != first_dataset.get("sha256"):
            raise ValueError("Không thể gộp report có dataset hash khác nhau.")
        if report.get("configuration") != first_configuration:
            raise ValueError("Không thể gộp report có cấu hình khác nhau.")
        if report.get("model") != first_model:
            raise ValueError("Không thể gộp report dùng model khác nhau.")
        if report.get("source_tree_sha256") != first_source_sha256:
            raise ValueError("Không thể gộp report có source tree hash khác nhau.")
        if report.get("corpus_sha256") != first_corpus_sha256:
            raise ValueError("Không thể gộp report có corpus hash khác nhau.")
        if {case["id"] for case in report["cases"]} != {
            case["id"] for case in reports[0]["cases"]
        }:
            raise ValueError("Không thể gộp report có bộ case khác nhau.")
    return reports


def _rate(rows: list[dict], key: str) -> str:
    total = sum(len(report["cases"]) for report in rows)
    matched = sum(
        int(case.get(key, False))
        for report in rows
        for case in report["cases"]
    )
    return f"{matched}/{total} ({matched / total:.1%})" if total else "n/a"


def _mean_metric(reports: list[dict], key: str) -> float | None:
    values = [
        report.get("metrics", {}).get(key)
        for report in reports
        if isinstance(report.get("metrics", {}).get(key), (int, float))
    ]
    return sum(values) / len(values) if values else None


def build_markdown(reports: list[dict], paths: list[Path]) -> str:
    first = reports[0]
    cases_by_id = {
        case["id"]: case for case in first["cases"]
    }
    maps = [
        {case["id"]: case for case in report["cases"]}
        for report in reports
    ]
    stable_rows = []
    for case_id, case in cases_by_id.items():
        structural_passes = sum(
            bool(run_map[case_id].get("structural_pass")) for run_map in maps
        )
        status_matches = sum(
            bool(run_map[case_id].get("status_match")) for run_map in maps
        )
        stable_rows.append(
            f"| `{case_id}` | {case.get('difficulty', 'n/a')} | "
            f"{status_matches}/{len(reports)} | "
            f"{structural_passes}/{len(reports)} |"
        )

    metrics = first.get("metrics", {})
    run_rows = []
    for path, report in zip(paths, reports, strict=True):
        run_metrics = report.get("metrics", {})
        run_rows.append(
            f"| `{path.name}` | "
            f"{run_metrics.get('status_matches', 0)}/{run_metrics.get('cases', 0)} | "
            f"{run_metrics.get('structural_passes', 0)}/{run_metrics.get('cases', 0)} | "
            f"{run_metrics.get('mean_in_corpus_expected_clause_recall', 0):.3f} | "
            f"{run_metrics.get('mean_in_corpus_expected_evidence_clause_recall', 0):.3f} |"
        )

    mean_latency = _mean_metric(reports, "mean_case_latency_seconds")
    mean_completion_tokens = _mean_metric(
        reports,
        "mean_completion_tokens_per_case",
    )
    source_revision = first.get("source_revision", {})
    return "\n".join(
        [
            "# VietLaw situational benchmark summary",
            "",
            f"- Dataset: `{first.get('dataset', {}).get('id')}` "
            f"(SHA-256 `{first.get('dataset', {}).get('sha256')}`)",
            f"- Cases per run: {len(first['cases'])}; independent runs: {len(reports)}",
            f"- Model: `{first.get('model')}`; configuration: "
            f"`{json.dumps(first.get('configuration', {}), ensure_ascii=False, sort_keys=True)}`",
            f"- Source revision: `{source_revision.get('revision')}`; "
            f"working tree dirty: `{source_revision.get('working_tree_dirty')}`; "
            f"source tree SHA-256: `{first.get('source_tree_sha256')}`",
            f"- Corpus SHA-256: `{first.get('corpus_sha256')}`",
            "",
            "## Aggregate",
            "",
            f"- Status matches: {_rate(reports, 'status_match')}",
            f"- Structural passes (status plus complete expected citation labels): "
            f"{_rate(reports, 'structural_pass')}",
            f"- Mean expected citation clause recall across runs: "
            f"{_mean_metric(reports, 'mean_in_corpus_expected_clause_recall'):.3f}",
            f"- Mean evidence clause recall across runs: "
            f"{_mean_metric(reports, 'mean_in_corpus_expected_evidence_clause_recall'):.3f}",
            f"- Mean case latency: {mean_latency:.2f}s" if mean_latency is not None else "- Mean case latency: n/a",
            f"- Mean completion tokens per case: {mean_completion_tokens:.1f}" if mean_completion_tokens is not None else "- Mean completion tokens per case: n/a",
            "",
            "## Per-run results",
            "",
            "| Run | Status matches | Structural passes | Citation clause recall | Evidence clause recall |",
            "|---|---:|---:|---:|---:|",
            *run_rows,
            "",
            "## Per-case repeatability",
            "",
            "| Case | Difficulty | Status matches | Structural passes |",
            "|---|---|---:|---:|",
            *stable_rows,
            "",
            "## Interpretation limits",
            "",
            "Structural pass measures expected status and expected citation labels; it does not prove that every legal claim is correct, complete, or supported by its citation. Review `required_points` and `must_not_conclude` in every raw report, and bind that manual review to the exact dataset hash and source revision above. These runs are project evaluation evidence, not legal certification or production-readiness evidence.",
            "",
        ]
    )


def main() -> int:
    args = parse_args()
    try:
        reports = _load_reports([path.resolve() for path in args.run])
        markdown = build_markdown(reports, [path.resolve() for path in args.run])
    except (OSError, json.JSONDecodeError, ValueError, KeyError) as exc:
        print(f"Không thể tổng hợp report: {type(exc).__name__}: {exc}")
        return 2

    if args.output:
        output_path = args.output.resolve()
        if output_path.exists():
            print(f"Không ghi đè report đã có: {output_path}")
            return 2
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(markdown, encoding="utf-8")
        print(f"Summary: {output_path}")
    else:
        sys.stdout.write(markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
