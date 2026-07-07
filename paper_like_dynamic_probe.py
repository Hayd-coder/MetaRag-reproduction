from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a paper-like MetaRAG probe that disables the strong heuristic early-stop "
            "policy and then summarize the LLM's dynamic path choices."
        )
    )
    parser.add_argument(
        "--data",
        default=str(Path("data") / "ipdb_metarag_ready_cap1000.csv"),
        help="Dataset file to evaluate.",
    )
    parser.add_argument(
        "--query-ids",
        nargs="*",
        default=None,
        help="Optional explicit query IDs. Overrides --query-splits.",
    )
    parser.add_argument(
        "--query-splits",
        nargs="*",
        default=["test"],
        help="Dataset splits to sample from when --query-ids is not provided.",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=10,
        help="Maximum number of queries to run when selecting by split.",
    )
    parser.add_argument(
        "--shuffle-queries",
        action="store_true",
        help="Shuffle split-selected queries before applying --max-queries.",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="Random seed for shuffled query sampling.",
    )
    parser.add_argument(
        "--hide-splits",
        nargs="*",
        default=["val", "test"],
        help="Splits whose owner labels should be hidden when constructing the graph.",
    )
    parser.add_argument(
        "--disable-meta-paths",
        nargs="*",
        default=[],
        help="Optional meta paths to disable, for example: --disable-meta-paths m6",
    )
    parser.add_argument(
        "--query-input-field",
        choices=("website_id", "ip"),
        default="website_id",
        help="Record identifier shown to the LLM in prompts.",
    )
    parser.add_argument(
        "--query-context-mode",
        choices=("full", "input-only", "paper-ip-key"),
        default="full",
        help=(
            "How much query-side context is shown to the LLM. Use 'input-only' "
            "for strict IP-only probing. Use 'paper-ip-key' to show the query "
            "website's observable domain/html/infrastructure fields while treating "
            "the IP identifier only as the lookup key."
        ),
    )
    parser.add_argument(
        "--retrieval-termination-policy",
        choices=("heuristic", "paper", "llm"),
        default="llm",
        help=(
            "Use 'llm' for pure LLM path decisions with no bootstrap, heuristic early "
            "stop, top-K convergence, or local final-answer overrides."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=("debug", "api"),
        default="api",
        help="LLM backend mode.",
    )
    parser.add_argument(
        "--provider",
        choices=("deepseek", "openai", "gemini"),
        default="openai",
        help="Provider used when backend=api.",
    )
    parser.add_argument(
        "--model",
        default="gpt-5.4",
        help="Model name for backend=api.",
    )
    parser.add_argument(
        "--base-url",
        default="https://kuaipao.ai/v1",
        help="Provider base URL for backend=api.",
    )
    parser.add_argument(
        "--llm-timeout-seconds",
        type=int,
        default=180,
        help="Timeout per LLM request.",
    )
    parser.add_argument(
        "--llm-max-retries",
        type=int,
        default=6,
        help="Maximum number of LLM retries.",
    )
    parser.add_argument(
        "--llm-retry-backoff-seconds",
        type=float,
        default=3.0,
        help="Initial retry backoff in seconds.",
    )
    parser.add_argument(
        "--path-trace-limit",
        type=int,
        default=64,
        help="Maximum number of serialized paths to keep per query in the JSONL trace.",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="Prefix for generated outputs. Defaults to data/ipdb_paper_probe_<N>q.",
    )
    parser.add_argument(
        "--skip-path-diagnostics",
        action="store_true",
        help="Skip offline m1-m6 availability diagnostics after evaluation.",
    )
    parser.add_argument(
        "--path-diagnostic-preview-limit",
        type=int,
        default=5,
        help="Top owner/path previews retained per query and meta-path in diagnostics.",
    )
    return parser.parse_args()


def parse_json_field(value, default):
    if value in (None, "", "None"):
        return default
    if isinstance(value, (dict, list)):
        return value
    return json.loads(str(value))


def safe_int(value, default: int = 0) -> int:
    if value in (None, "", "None"):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def safe_float(value, default: float = 0.0) -> float:
    if value in (None, "", "None"):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def choose_output_prefix(args: argparse.Namespace) -> Path:
    if args.output_prefix:
        return Path(args.output_prefix)
    if args.query_ids:
        query_count = len(args.query_ids)
    else:
        query_count = args.max_queries
    dataset_stem = Path(args.data).stem
    if args.query_context_mode == "full":
        mode_suffix = ""
    elif args.query_context_mode == "input-only":
        mode_suffix = "_inputonly"
    else:
        mode_suffix = "_paperipkey"
    return (
        Path("data")
        / f"{dataset_stem}_{args.retrieval_termination_policy}{mode_suffix}_probe_{query_count}q"
    )


def build_eval_command(args: argparse.Namespace, output_prefix: Path) -> List[str]:
    csv_path = str(output_prefix.with_suffix(".csv"))
    metrics_path = str(output_prefix.with_name(output_prefix.name + "_metrics.json"))
    paths_path = str(output_prefix.with_name(output_prefix.name + "_paths.jsonl"))
    command = [
        sys.executable,
        "evaluate_metarag.py",
        "--data",
        args.data,
        "--hide-splits",
        *args.hide_splits,
        "--query-input-field",
        args.query_input_field,
        "--query-context-mode",
        args.query_context_mode,
        "--backend",
        args.backend,
        "--provider",
        args.provider,
        "--model",
        args.model,
        "--base-url",
        args.base_url,
        "--llm-timeout-seconds",
        str(args.llm_timeout_seconds),
        "--llm-max-retries",
        str(args.llm_max_retries),
        "--llm-retry-backoff-seconds",
        str(args.llm_retry_backoff_seconds),
        "--retrieval-termination-policy",
        args.retrieval_termination_policy,
        "--output",
        csv_path,
        "--metrics-output",
        metrics_path,
        "--path-trace-output",
        paths_path,
        "--path-trace-limit",
        str(args.path_trace_limit),
    ]
    if args.disable_meta_paths:
        command.extend(["--disable-meta-paths", *args.disable_meta_paths])
    if args.query_ids:
        command.extend(["--query-ids", *args.query_ids])
    else:
        command.extend(["--query-splits", *args.query_splits])
        if args.shuffle_queries:
            command.append("--shuffle-queries")
            command.extend(["--sample-seed", str(args.sample_seed)])
        if args.max_queries is not None:
            command.extend(["--max-queries", str(args.max_queries)])
    return command


def build_path_diagnostics_command(args: argparse.Namespace, output_prefix: Path) -> List[str]:
    csv_path = str(output_prefix.with_suffix(".csv"))
    paths_path = str(output_prefix.with_name(output_prefix.name + "_paths.jsonl"))
    command = [
        sys.executable,
        "diagnose_path_availability.py",
        "--data",
        args.data,
        "--results",
        csv_path,
        "--path-trace",
        paths_path,
        "--hide-splits",
        *args.hide_splits,
        "--query-input-field",
        args.query_input_field,
        "--output-prefix",
        str(output_prefix),
        "--path-preview-limit",
        str(args.path_diagnostic_preview_limit),
    ]
    return command


def load_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_jsonl_rows(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarize_request_sequence(dynamic_round_traces: Sequence[Dict[str, object]]) -> List[str]:
    lines: List[str] = []
    for round_trace in dynamic_round_traces:
        requests = round_trace.get("parsed_requests") or []
        if requests:
            request_summary = ", ".join(
                f"{request.get('meta_path')}@{request.get('website_id')}" for request in requests
            )
        else:
            request_summary = "none"
        lines.append(
            "round {round_index}: decision={decision}; requests={requests}".format(
                round_index=round_trace.get("round_index"),
                decision=round_trace.get("decision"),
                requests=request_summary,
            )
        )
    return lines


def analyze_probe_results(
    csv_rows: Sequence[Dict[str, str]],
    path_trace_rows: Sequence[Dict[str, object]],
    output_prefix: Path,
) -> Dict[str, object]:
    path_trace_by_query_id = {
        str(row.get("query_id") or ""): row for row in path_trace_rows if row.get("query_id")
    }
    status_counts = Counter(str(row.get("status") or "unknown") for row in csv_rows)
    stop_reason_counts = Counter(
        str(row.get("dynamic_stop_reason") or "unknown")
        for row in csv_rows
        if row.get("status") != "error"
    )
    request_counts = Counter()
    first_request_counts = Counter()
    dynamic_decision_rounds: List[int] = []
    dynamic_retrieval_rounds: List[int] = []
    query_times: List[float] = []
    llm_times: List[float] = []
    per_query_details: List[Dict[str, object]] = []

    for row in csv_rows:
        query_id = str(row.get("query_id") or "")
        trace_row = path_trace_by_query_id.get(query_id, {})
        dynamic_traces = list(trace_row.get("dynamic_round_traces") or [])
        dynamic_decision_rounds.append(safe_int(row.get("dynamic_decision_rounds")))
        dynamic_retrieval_rounds.append(safe_int(row.get("dynamic_retrieval_rounds")))
        query_times.append(safe_float(row.get("query_elapsed_seconds")))
        llm_times.append(safe_float(row.get("llm_elapsed_seconds")))

        first_round_recorded = False
        for round_trace in dynamic_traces:
            parsed_requests = round_trace.get("parsed_requests") or []
            for request in parsed_requests:
                meta_path = str(request.get("meta_path") or "unknown")
                request_counts[meta_path] += 1
                if not first_round_recorded:
                    first_request_counts[meta_path] += 1
                    first_round_recorded = True

        per_query_details.append(
            {
                "query_id": query_id,
                "query_input_id": row.get("query_input_id"),
                "status": row.get("status"),
                "gold_owner": row.get("gold_owner"),
                "predicted_owner": row.get("predicted_owner"),
                "dynamic_stop_reason": row.get("dynamic_stop_reason"),
                "llm_dynamic_call_count": safe_int(row.get("llm_dynamic_call_count")),
                "dynamic_decision_rounds": safe_int(row.get("dynamic_decision_rounds")),
                "dynamic_retrieval_rounds": safe_int(row.get("dynamic_retrieval_rounds")),
                "requested_meta_path_counts": parse_json_field(
                    row.get("requested_meta_path_counts"), {}
                ),
                "query_elapsed_seconds": safe_float(row.get("query_elapsed_seconds")),
                "dynamic_round_trace_lines": summarize_request_sequence(dynamic_traces),
            }
        )

    successful_rows = [row for row in csv_rows if row.get("status") != "error"]
    correct_rows = [row for row in csv_rows if row.get("status") == "ok"]
    relaxed_rows = [row for row in csv_rows if row.get("status") in {"ok", "relaxed_ok"}]
    llm_dynamic_participants = sum(
        1 for row in csv_rows if safe_int(row.get("llm_dynamic_call_count")) > 0
    )
    dynamic_retrieval_participants = sum(
        1 for row in csv_rows if safe_int(row.get("dynamic_retrieval_rounds")) > 0
    )

    summary = {
        "query_count": len(csv_rows),
        "successful_query_count": len(successful_rows),
        "strict_correct_count": len(correct_rows),
        "relaxed_correct_count": len(relaxed_rows),
        "strict_accuracy": (len(correct_rows) / len(successful_rows)) if successful_rows else None,
        "relaxed_accuracy": (len(relaxed_rows) / len(successful_rows)) if successful_rows else None,
        "status_counts": dict(sorted(status_counts.items())),
        "dynamic_stop_reason_counts": dict(sorted(stop_reason_counts.items())),
        "llm_dynamic_participants": llm_dynamic_participants,
        "dynamic_retrieval_participants": dynamic_retrieval_participants,
        "average_dynamic_decision_rounds": (
            sum(dynamic_decision_rounds) / len(dynamic_decision_rounds) if dynamic_decision_rounds else 0.0
        ),
        "average_dynamic_retrieval_rounds": (
            sum(dynamic_retrieval_rounds) / len(dynamic_retrieval_rounds) if dynamic_retrieval_rounds else 0.0
        ),
        "average_query_elapsed_seconds": (
            sum(query_times) / len(query_times) if query_times else 0.0
        ),
        "average_llm_elapsed_seconds": (sum(llm_times) / len(llm_times) if llm_times else 0.0),
        "requested_meta_path_counts": dict(sorted(request_counts.items())),
        "first_request_meta_path_counts": dict(sorted(first_request_counts.items())),
        "per_query_details": per_query_details,
        "csv_output": str(output_prefix.with_suffix(".csv")),
        "path_trace_output": str(output_prefix.with_name(output_prefix.name + "_paths.jsonl")),
        "metrics_output": str(output_prefix.with_name(output_prefix.name + "_metrics.json")),
    }
    return summary


def format_percentage(value: float | None) -> str:
    if value is None:
        return "None"
    return f"{value * 100:.2f}%"


def render_markdown_report(summary: Dict[str, object]) -> str:
    lines = [
        "# Paper-like Dynamic Probe",
        "",
        "## Overview",
        f"- Query count: {summary['query_count']}",
        f"- Successful queries: {summary['successful_query_count']}",
        f"- Strict correct: {summary['strict_correct_count']} ({format_percentage(summary['strict_accuracy'])})",
        f"- Relaxed correct: {summary['relaxed_correct_count']} ({format_percentage(summary['relaxed_accuracy'])})",
        f"- LLM dynamic participants: {summary['llm_dynamic_participants']}",
        f"- Dynamic retrieval participants: {summary['dynamic_retrieval_participants']}",
        f"- Average dynamic decision rounds: {summary['average_dynamic_decision_rounds']:.2f}",
        f"- Average dynamic retrieval rounds: {summary['average_dynamic_retrieval_rounds']:.2f}",
        f"- Average query time (s): {summary['average_query_elapsed_seconds']:.2f}",
        f"- Average LLM time (s): {summary['average_llm_elapsed_seconds']:.2f}",
        "",
        "## Stop Reasons",
    ]
    for reason, count in summary["dynamic_stop_reason_counts"].items():
        lines.append(f"- {reason}: {count}")
    lines.extend(["", "## Requested Meta Paths"])
    for meta_path, count in summary["requested_meta_path_counts"].items():
        lines.append(f"- {meta_path}: {count}")
    lines.extend(["", "## First Requested Meta Paths"])
    for meta_path, count in summary["first_request_meta_path_counts"].items():
        lines.append(f"- {meta_path}: {count}")
    lines.extend(["", "## Per-query Dynamic Traces"])
    for detail in summary["per_query_details"]:
        lines.append(
            "- {query_id} (input={query_input_id}) | status={status} | gold={gold_owner} | predicted={predicted_owner} | "
            "stop={dynamic_stop_reason} | dynamic_calls={llm_dynamic_call_count} | "
            "decision_rounds={dynamic_decision_rounds} | retrieval_rounds={dynamic_retrieval_rounds} | "
            "time={query_elapsed_seconds:.2f}s".format(**detail)
        )
        for trace_line in detail["dynamic_round_trace_lines"]:
            lines.append(f"  {trace_line}")
    lines.extend(
        [
            "",
            "## Files",
            f"- CSV: {summary['csv_output']}",
            f"- Paths: {summary['path_trace_output']}",
            f"- Metrics: {summary['metrics_output']}",
        ]
    )
    return "\n".join(lines) + "\n"


def write_outputs(output_prefix: Path, summary: Dict[str, object]) -> None:
    analysis_json_path = output_prefix.with_name(output_prefix.name + "_analysis.json")
    analysis_md_path = output_prefix.with_name(output_prefix.name + "_analysis.md")
    analysis_json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    analysis_md_path.write_text(render_markdown_report(summary), encoding="utf-8")
    print(f"[Analysis JSON] {analysis_json_path}")
    print(f"[Analysis Markdown] {analysis_md_path}")


def main() -> None:
    args = parse_args()
    output_prefix = choose_output_prefix(args)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    command = build_eval_command(args, output_prefix)
    print("[Paper-like Probe Command]")
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True)

    csv_rows = load_csv_rows(output_prefix.with_suffix(".csv"))
    path_trace_rows = load_jsonl_rows(
        output_prefix.with_name(output_prefix.name + "_paths.jsonl")
    )
    summary = analyze_probe_results(csv_rows, path_trace_rows, output_prefix)
    write_outputs(output_prefix, summary)
    if not args.skip_path_diagnostics:
        diagnostics_command = build_path_diagnostics_command(args, output_prefix)
        print("[Path Diagnostics Command]")
        print(" ".join(diagnostics_command), flush=True)
        subprocess.run(diagnostics_command, check=True)


if __name__ == "__main__":
    main()
