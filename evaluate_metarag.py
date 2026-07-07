from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from config import (
    DEFAULT_LLM_BASE_URL,
    DEFAULT_HIDDEN_SPLITS,
    DEFAULT_LLM_BACKEND,
    DEFAULT_LLM_MAX_RETRIES,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_LLM_RETRY_BACKOFF_SECONDS,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    PROVIDER_API_KEY_ENV_VARS,
)
from dataset import (
    INPUT_IDENTIFIER_FIELDS,
    WebsiteRecord,
    build_graph_from_records,
    load_website_records,
    normalize_split_name,
    summarize_records,
)
from main import (
    MetaRAGEngine,
    QUERY_CONTEXT_MODES,
    RETRIEVAL_TERMINATION_POLICIES,
    create_llm,
    extract_final_owner_name,
    print_console_safe,
    print_dataset_summary,
)
from scorer import calculate_path_score


RELAXED_OWNER_STOPWORDS = {
    "co",
    "company",
    "corp",
    "corporation",
    "group",
    "inc",
    "in",
    "india",
    "limited",
    "ltd",
    "llc",
    "pvt",
    "private",
    "services",
    "service",
}


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Batch evaluation for the MetaRAG prototype")
    parser.add_argument(
        "--data",
        default=str(Path("data") / "example_websites.jsonl"),
        help="Path to a dataset file in json, jsonl, csv, or tsv format.",
    )
    parser.add_argument(
        "--query-splits",
        nargs="*",
        default=list(DEFAULT_HIDDEN_SPLITS),
        help="Evaluate labeled records from these splits when --query-ids is not provided.",
    )
    parser.add_argument(
        "--query-ids",
        nargs="*",
        default=None,
        help="Explicit record IDs to evaluate. Overrides --query-splits when provided.",
    )
    parser.add_argument(
        "--hide-splits",
        nargs="*",
        default=list(DEFAULT_HIDDEN_SPLITS),
        help="Splits whose owner labels should be hidden when constructing the graph.",
    )
    parser.add_argument(
        "--disable-html-similarity",
        action="store_true",
        help="Disable automatic SimHash-based HTML similarity edge construction.",
    )
    parser.add_argument(
        "--query-input-field",
        choices=INPUT_IDENTIFIER_FIELDS,
        default="website_id",
        help=(
            "Record identifier shown to the LLM in prompts. Use 'ip' to make the "
            "website IP the LLM-facing input while keeping internal graph IDs stable."
        ),
    )
    parser.add_argument(
        "--query-context-mode",
        choices=QUERY_CONTEXT_MODES,
        default=QUERY_CONTEXT_MODES[0],
        help=(
            "How much query-side context is shown to the LLM. 'full' includes the "
            "query record's URL/domain/html/IP/infrastructure fields. 'input-only' "
            "shows only the LLM-facing query identifier; other fields can enter the "
            "prompt only through retrieved related records. 'paper-ip-key' keeps the "
            "IP as the LLM-facing lookup key while exposing the query website's "
            "domain/html/C-block/ASN/BGP/location fields, with owner hidden."
        ),
    )
    parser.add_argument(
        "--disable-meta-paths",
        nargs="*",
        default=[],
        choices=("m1", "m2", "m3", "m4", "m5", "m6"),
        help="Disable selected meta-path retrievers, for example: --disable-meta-paths m6",
    )
    parser.add_argument(
        "--retrieval-termination-policy",
        choices=RETRIEVAL_TERMINATION_POLICIES,
        default=RETRIEVAL_TERMINATION_POLICIES[0],
        help=(
            "Policy used to terminate retrieval. 'heuristic' preserves the strong "
            "owner-consensus early stop; 'paper' uses LLM sufficiency decisions plus "
            "top-K convergence; 'llm' disables bootstrap, heuristic early stop, "
            "top-K convergence, and local final-answer overrides."
        ),
    )
    parser.add_argument(
        "--continue-on-empty-retrieval",
        action="store_true",
        help=(
            "Do not terminate immediately when a requested retrieval path returns zero "
            "records. The zero-result path is reported back to the LLM in the next "
            "round so it can decide whether to switch paths."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=("debug", "api"),
        default=DEFAULT_LLM_BACKEND,
        help="LLM backend mode. 'debug' is a rule-based stand-in; 'api' calls a real model API.",
    )
    parser.add_argument(
        "--provider",
        choices=("deepseek", "openai", "gemini"),
        default=DEFAULT_LLM_PROVIDER,
        help="Provider used when backend=api.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_LLM_MODEL,
        help="Override the model name. If omitted, the provider default or .env default is used.",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_LLM_BASE_URL,
        help="Override the provider base URL.",
    )
    parser.add_argument(
        "--llm-timeout-seconds",
        type=int,
        default=DEFAULT_LLM_TIMEOUT_SECONDS,
        help="Timeout in seconds for each individual LLM API request.",
    )
    parser.add_argument(
        "--llm-max-retries",
        type=int,
        default=DEFAULT_LLM_MAX_RETRIES,
        help="Maximum number of attempts for each LLM API request.",
    )
    parser.add_argument(
        "--llm-retry-backoff-seconds",
        type=float,
        default=DEFAULT_LLM_RETRY_BACKOFF_SECONDS,
        help="Initial backoff in seconds between LLM API retries; doubles after each failure.",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=None,
        help="Optional cap on the number of evaluation queries.",
    )
    parser.add_argument(
        "--shuffle-queries",
        action="store_true",
        help="Shuffle split-selected evaluation queries before applying --max-queries.",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="Random seed used when --shuffle-queries is enabled.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional CSV path for per-query evaluation results.",
    )
    parser.add_argument(
        "--metrics-output",
        default=None,
        help="Optional JSON path for aggregated reasoning/LLM/graph metrics.",
    )
    parser.add_argument(
        "--path-trace-output",
        default=None,
        help=(
            "Optional JSONL path for detailed per-query retrieval paths. "
            "Each line stores one query and its serialized path traces."
        ),
    )
    parser.add_argument(
        "--path-trace-limit",
        type=int,
        default=32,
        help=(
            "Maximum number of serialized paths to keep per query in --path-trace-output. "
            "Use 0 to keep all serialized paths."
        ),
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop the whole evaluation immediately when a single query fails.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the existing --output CSV. Successful rows are reused and skipped.",
    )
    return parser


def select_eval_records(
    records: Sequence[WebsiteRecord],
    query_ids: Optional[Sequence[str]],
    query_splits: Sequence[str],
    max_queries: Optional[int],
    shuffle_queries: bool = False,
    sample_seed: int = 42,
    query_input_field: str = "website_id",
) -> List[WebsiteRecord]:
    records_by_id = {record.website_id: record for record in records}

    if query_ids:
        selected = []
        for website_id in query_ids:
            if website_id not in records_by_id:
                raise ValueError(f"Unknown record ID in --query-ids: {website_id}")
            selected.append(records_by_id[website_id])
    else:
        wanted_splits = {normalize_split_name(split) for split in query_splits}
        selected = [
            record
            for record in records
            if record.owner_name and record.split in wanted_splits
        ]
        if query_input_field == "ip":
            selected = [record for record in selected if record.ip]
        if shuffle_queries:
            random.Random(sample_seed).shuffle(selected)

    if max_queries is not None:
        selected = selected[: max(0, max_queries)]
    return selected


def normalize_owner_name(value: Optional[str]) -> str:
    if not value:
        return ""
    normalized = unicodedata.normalize("NFKC", str(value)).casefold()
    return " ".join(normalized.strip().split())


def normalize_owner_name_relaxed(value: Optional[str]) -> str:
    normalized = normalize_owner_name(value)
    if not normalized:
        return ""

    normalized = normalized.replace("&", " and ")
    normalized = unicodedata.normalize("NFKD", normalized)
    tokens = []
    for raw_token in re.split(r"\s+", normalized):
        compact = "".join(character for character in raw_token if character.isalnum())
        if compact:
            tokens.append(compact)
    filtered_tokens = [
        token
        for token in tokens
        if token and token not in RELAXED_OWNER_STOPWORDS
    ]
    return " ".join(filtered_tokens)


def compare_owner_names(predicted_owner: Optional[str], gold_owner: Optional[str]) -> Optional[bool]:
    if not gold_owner:
        return None
    return normalize_owner_name(predicted_owner) == normalize_owner_name(gold_owner)


def compare_owner_names_relaxed(predicted_owner: Optional[str], gold_owner: Optional[str]) -> Optional[bool]:
    if not gold_owner:
        return None

    normalized_predicted = normalize_owner_name_relaxed(predicted_owner)
    normalized_gold = normalize_owner_name_relaxed(gold_owner)
    if not normalized_predicted or not normalized_gold:
        return normalized_predicted == normalized_gold
    return (
        normalized_predicted == normalized_gold
        or normalized_predicted in normalized_gold
        or normalized_gold in normalized_predicted
    )


def json_dumps_compact(value: object) -> Optional[str]:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def summarize_path_preview(
    paths: Sequence[object],
    predicted_owner: Optional[str] = None,
    limit: int = 8,
) -> List[Dict[str, object]]:
    preview: List[Dict[str, object]] = []
    seen = set()
    for path in paths or ():
        target_owner = getattr(path, "owner_name", None)
        if predicted_owner is not None and compare_owner_names(target_owner, predicted_owner) is not True:
            continue
        target_website_id = getattr(path, "end_website_id", None)
        path_description = getattr(path, "description", None)
        website_hops = tuple(getattr(path, "website_hops", ()) or ())
        key = (target_website_id, target_owner, path_description, website_hops)
        if key in seen:
            continue
        seen.add(key)
        preview.append(
            {
                "target_website_id": target_website_id,
                "target_owner": target_owner,
                "path_score": round(
                    calculate_path_score(getattr(path, "segments", ()) or ()),
                    3,
                ),
                "website_hops": list(website_hops),
                "path_description": path_description,
            }
        )
    preview.sort(
        key=lambda item: (
            -float(item.get("path_score", 0.0)),
            str(item.get("target_website_id") or ""),
            str(item.get("path_description") or ""),
        )
    )
    return preview[:limit]


def serialize_path_segments(segments: Sequence[object]) -> List[Dict[str, object]]:
    serialized: List[Dict[str, object]] = []
    for segment in segments or ():
        serialized.append(
            {
                "meta_path": getattr(segment, "meta_path", None),
                "relation_path": list(getattr(segment, "relation_path", ()) or ()),
                "node_path": list(getattr(segment, "node_path", ()) or ()),
                "description": getattr(segment, "description", None),
                "ip1": getattr(segment, "ip1", None),
                "ip2": getattr(segment, "ip2", None),
            }
        )
    return serialized


def serialize_path_traces(
    paths: Sequence[object],
    predicted_owner: Optional[str] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, object]]:
    serialized: List[Dict[str, object]] = []
    seen = set()
    for path in paths or ():
        target_owner = getattr(path, "owner_name", None)
        if predicted_owner is not None and compare_owner_names(target_owner, predicted_owner) is not True:
            continue
        target_website_id = getattr(path, "end_website_id", None)
        path_description = getattr(path, "description", None)
        website_hops = tuple(getattr(path, "website_hops", ()) or ())
        key = (target_website_id, target_owner, path_description, website_hops)
        if key in seen:
            continue
        seen.add(key)
        serialized.append(
            {
                "target_website_id": target_website_id,
                "target_owner": target_owner,
                "owner_tags": list(getattr(path, "owner_tags", ()) or ()),
                "path_score": round(
                    calculate_path_score(getattr(path, "segments", ()) or ()),
                    3,
                ),
                "website_hops": list(website_hops),
                "path_description": path_description,
                "segments": serialize_path_segments(getattr(path, "segments", ()) or ()),
            }
        )
    serialized.sort(
        key=lambda item: (
            -float(item.get("path_score", 0.0)),
            str(item.get("target_website_id") or ""),
            str(item.get("path_description") or ""),
        )
    )
    if limit is not None and limit > 0:
        return serialized[:limit]
    return serialized


def build_path_trace_record(
    query_record: WebsiteRecord,
    predicted_owner: Optional[str],
    row_status: str,
    error_message: Optional[str],
    reasoning_metrics: Optional[Dict[str, object]],
    memory_paths: Sequence[object],
    path_trace_limit: Optional[int],
) -> Dict[str, object]:
    reasoning_metrics = reasoning_metrics or {}
    return {
        "query_id": query_record.website_id,
        "split": query_record.split,
        "gold_owner": query_record.owner_name,
        "predicted_owner": predicted_owner,
        "status": row_status,
        "error_message": error_message,
        "query_domain": query_record.domain,
        "query_ip": query_record.ip,
        "query_input_id": reasoning_metrics.get("query_input_id"),
        "query_city": query_record.city,
        "retrieval_termination_policy": reasoning_metrics.get("retrieval_termination_policy"),
        "query_context_mode": reasoning_metrics.get("query_context_mode"),
        "continue_on_empty_retrieval": reasoning_metrics.get("continue_on_empty_retrieval"),
        "empty_retrieval_failure_count": reasoning_metrics.get("empty_retrieval_failure_count"),
        "empty_retrieval_failures": list(reasoning_metrics.get("empty_retrieval_failures") or ()),
        "bootstrap_meta_paths": list(reasoning_metrics.get("bootstrap_meta_paths") or ()),
        "used_meta_paths": list(reasoning_metrics.get("used_meta_paths") or ()),
        "dynamic_stop_reason": reasoning_metrics.get("dynamic_stop_reason"),
        "retrieved_path_count": reasoning_metrics.get("retrieved_path_count"),
        "serialized_path_limit": path_trace_limit,
        "dynamic_round_traces": list(reasoning_metrics.get("dynamic_round_traces") or ()),
        "all_paths": serialize_path_traces(memory_paths, limit=path_trace_limit),
        "predicted_owner_paths": serialize_path_traces(
            memory_paths,
            predicted_owner=predicted_owner,
            limit=path_trace_limit,
        ),
    }


def parse_json_object(value: object, default):
    if value in (None, "", "None"):
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(str(value))
    except json.JSONDecodeError:
        return default


def safe_int(value: object) -> Optional[int]:
    try:
        if value in (None, "", "None"):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def safe_float(value: object) -> Optional[float]:
    try:
        if value in (None, "", "None"):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_bool(value: object) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    normalized = normalize_owner_name(value)
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    return None


def derive_row_status(
    is_correct: Optional[bool],
    is_relaxed_correct: Optional[bool],
    error_message: Optional[str] = None,
) -> str:
    if error_message:
        return "error"
    if is_correct is True:
        return "ok"
    if is_relaxed_correct is True:
        return "relaxed_ok"
    if is_correct is False:
        return "miss"
    return "n/a"


def summarize_results(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    successful_rows = [row for row in rows if row.get("status") != "error"]
    error_rows = [row for row in rows if row.get("status") == "error"]
    labeled_rows = [row for row in successful_rows if row["gold_owner"]]
    correct_rows = [row for row in labeled_rows if row["is_correct"] is True]
    relaxed_correct_rows = [row for row in labeled_rows if row["is_relaxed_correct"] is True]
    none_rows = [
        row
        for row in successful_rows
        if normalize_owner_name(str(row["predicted_owner"] or "")) in {"", "none"}
    ]

    split_counter = Counter(str(row["split"]) for row in successful_rows)
    split_correct_counter = Counter(
        str(row["split"]) for row in labeled_rows if row["is_correct"] is True
    )
    split_relaxed_correct_counter = Counter(
        str(row["split"]) for row in labeled_rows if row["is_relaxed_correct"] is True
    )

    split_accuracy = {}
    split_relaxed_accuracy = {}
    for split_name, total in sorted(split_counter.items()):
        labeled_total = sum(
            1 for row in labeled_rows if str(row["split"]) == split_name
        )
        if labeled_total == 0:
            split_accuracy[split_name] = None
            split_relaxed_accuracy[split_name] = None
            continue
        split_accuracy[split_name] = split_correct_counter[split_name] / labeled_total
        split_relaxed_accuracy[split_name] = (
            split_relaxed_correct_counter[split_name] / labeled_total
        )

    accuracy = len(correct_rows) / len(labeled_rows) if labeled_rows else None
    relaxed_accuracy = len(relaxed_correct_rows) / len(labeled_rows) if labeled_rows else None
    reasoning_mode_counts = Counter(
        str(row.get("reasoning_mode") or "unknown") for row in successful_rows
    )
    dynamic_stop_reason_counts = Counter(
        str(row.get("dynamic_stop_reason") or "unknown") for row in successful_rows
    )
    dynamic_retrieval_round_distribution = Counter()
    retrieval_round_distribution = Counter()
    meta_path_query_counts = Counter()
    meta_path_request_counts = Counter()
    meta_path_retrieved_path_counts = Counter()
    llm_total_elapsed_seconds = 0.0
    llm_total_tokens = 0
    llm_prompt_tokens = 0
    llm_completion_tokens = 0
    llm_token_tracked_queries = 0
    query_total_elapsed_seconds = 0.0
    consensus_fallback_count = 0
    query_self_fallback_count = 0
    owner_canonicalization_count = 0
    id_resolution_fallback_count = 0

    for row in successful_rows:
        dynamic_retrieval_rounds = safe_int(row.get("dynamic_retrieval_rounds"))
        if dynamic_retrieval_rounds is not None:
            dynamic_retrieval_round_distribution[dynamic_retrieval_rounds] += 1

        total_retrieval_rounds = safe_int(row.get("total_retrieval_rounds"))
        if total_retrieval_rounds is not None:
            retrieval_round_distribution[total_retrieval_rounds] += 1

        used_meta_paths = parse_json_object(row.get("used_meta_paths"), [])
        for meta_path in used_meta_paths:
            meta_path_query_counts[str(meta_path)] += 1

        for meta_path, count in parse_json_object(
            row.get("requested_meta_path_counts"), {}
        ).items():
            parsed_count = safe_int(count) or 0
            meta_path_request_counts[str(meta_path)] += parsed_count

        for meta_path, count in parse_json_object(
            row.get("retrieved_path_counts_by_meta_path"), {}
        ).items():
            parsed_count = safe_int(count) or 0
            meta_path_retrieved_path_counts[str(meta_path)] += parsed_count

        llm_elapsed = safe_float(row.get("llm_elapsed_seconds"))
        if llm_elapsed is not None:
            llm_total_elapsed_seconds += llm_elapsed

        query_elapsed = safe_float(row.get("query_elapsed_seconds"))
        if query_elapsed is not None:
            query_total_elapsed_seconds += query_elapsed

        total_tokens_value = safe_int(row.get("llm_total_tokens"))
        if total_tokens_value is not None:
            llm_token_tracked_queries += 1
            llm_total_tokens += total_tokens_value
            llm_prompt_tokens += safe_int(row.get("llm_prompt_tokens")) or 0
            llm_completion_tokens += safe_int(row.get("llm_completion_tokens")) or 0

        if safe_bool(row.get("consensus_fallback_applied")) is True:
            consensus_fallback_count += 1
        if safe_bool(row.get("query_self_identity_fallback_applied")) is True:
            query_self_fallback_count += 1
        if safe_bool(row.get("owner_canonicalization_applied")) is True:
            owner_canonicalization_count += 1
        id_resolution_fallback_count += safe_int(row.get("id_resolution_fallback_count")) or 0

    successful_query_count = len(successful_rows)
    dynamic_retrieval_round_percentages = {
        int(rounds): (count / successful_query_count if successful_query_count else 0.0)
        for rounds, count in sorted(dynamic_retrieval_round_distribution.items())
    }
    retrieval_round_percentages = {
        int(rounds): (count / successful_query_count if successful_query_count else 0.0)
        for rounds, count in sorted(retrieval_round_distribution.items())
    }

    return {
        "num_queries": len(rows),
        "num_successful_queries": len(successful_rows),
        "num_error_queries": len(error_rows),
        "num_labeled_queries": len(labeled_rows),
        "num_correct": len(correct_rows),
        "num_relaxed_correct": len(relaxed_correct_rows),
        "accuracy": accuracy,
        "relaxed_accuracy": relaxed_accuracy,
        "num_none_predictions": len(none_rows),
        "split_counts": dict(sorted(split_counter.items())),
        "split_accuracy": split_accuracy,
        "split_relaxed_accuracy": split_relaxed_accuracy,
        "reasoning_mode_counts": dict(sorted(reasoning_mode_counts.items())),
        "dynamic_stop_reason_counts": dict(sorted(dynamic_stop_reason_counts.items())),
        "dynamic_retrieval_round_distribution": dict(
            sorted(dynamic_retrieval_round_distribution.items())
        ),
        "dynamic_retrieval_round_percentages": dynamic_retrieval_round_percentages,
        "retrieval_round_distribution": dict(sorted(retrieval_round_distribution.items())),
        "retrieval_round_percentages": retrieval_round_percentages,
        "single_retrieval_queries": retrieval_round_distribution.get(1, 0),
        "multi_retrieval_queries": sum(
            count
            for rounds, count in retrieval_round_distribution.items()
            if rounds >= 2
        ),
        "zero_retrieval_queries": retrieval_round_distribution.get(0, 0),
        "meta_path_query_counts": dict(sorted(meta_path_query_counts.items())),
        "meta_path_request_counts": dict(sorted(meta_path_request_counts.items())),
        "meta_path_retrieved_path_counts": dict(
            sorted(meta_path_retrieved_path_counts.items())
        ),
        "llm_total_elapsed_seconds": llm_total_elapsed_seconds,
        "llm_average_elapsed_seconds": (
            llm_total_elapsed_seconds / len(successful_rows) if successful_rows else 0.0
        ),
        "llm_token_tracked_queries": llm_token_tracked_queries,
        "llm_total_tokens": llm_total_tokens if llm_token_tracked_queries else None,
        "llm_prompt_tokens": llm_prompt_tokens if llm_token_tracked_queries else None,
        "llm_completion_tokens": (
            llm_completion_tokens if llm_token_tracked_queries else None
        ),
        "llm_average_total_tokens": (
            llm_total_tokens / llm_token_tracked_queries
            if llm_token_tracked_queries
            else None
        ),
        "query_total_elapsed_seconds": query_total_elapsed_seconds,
        "query_average_elapsed_seconds": (
            query_total_elapsed_seconds / len(successful_rows) if successful_rows else 0.0
        ),
        "consensus_fallback_count": consensus_fallback_count,
        "query_self_fallback_count": query_self_fallback_count,
        "owner_canonicalization_count": owner_canonicalization_count,
        "id_resolution_fallback_count": id_resolution_fallback_count,
    }


def write_results_csv(output_path: str | Path, rows: Sequence[Dict[str, object]]) -> None:
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "query_id",
        "split",
        "gold_owner",
        "predicted_owner",
        "is_correct",
        "is_relaxed_correct",
        "status",
        "error_message",
        "query_url",
        "query_domain",
        "query_ip",
        "query_input_id",
        "query_city",
        "retrieval_termination_policy",
        "query_context_mode",
        "continue_on_empty_retrieval",
        "empty_retrieval_failure_count",
        "empty_retrieval_failures",
        "normalized_gold_owner",
        "normalized_predicted_owner",
        "relaxed_normalized_gold_owner",
        "relaxed_normalized_predicted_owner",
        "reasoning_mode",
        "bootstrap_meta_paths",
        "used_meta_paths",
        "bootstrap_retrieval_rounds",
        "dynamic_decision_rounds",
        "dynamic_retrieval_rounds",
        "total_retrieval_rounds",
        "dynamic_stop_reason",
        "dynamic_retrieval_request_count",
        "id_resolution_fallback_count",
        "retrieved_path_count",
        "requested_meta_path_counts",
        "retrieved_path_counts_by_meta_path",
        "query_self_candidate_found",
        "query_self_candidate_name",
        "consensus_fallback_applied",
        "query_self_identity_fallback_applied",
        "owner_canonicalization_applied",
        "query_elapsed_seconds",
        "llm_call_count",
        "llm_dynamic_call_count",
        "llm_identification_call_count",
        "llm_elapsed_seconds",
        "llm_prompt_tokens",
        "llm_completion_tokens",
        "llm_total_tokens",
        "llm_token_tracked_call_count",
        "path_trace_preview",
        "predicted_owner_path_trace_preview",
        "owner_candidate_summary",
        "final_result",
    ]
    with output_file.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def load_existing_results(
    output_path: str | Path,
    selected_records: Sequence[WebsiteRecord],
) -> Dict[str, Dict[str, object]]:
    output_file = Path(output_path)
    if not output_file.exists():
        return {}

    selected_ids = {record.website_id for record in selected_records}
    existing_rows: Dict[str, Dict[str, object]] = {}
    with output_file.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            query_id = (row.get("query_id") or "").strip()
            if not query_id or query_id not in selected_ids:
                continue
            normalized_row = dict(row)
            gold_owner = row.get("gold_owner") or None
            predicted_owner = row.get("predicted_owner") or None

            strict_match = _parse_csv_bool(row.get("is_correct"))
            if strict_match is None:
                strict_match = compare_owner_names(predicted_owner, gold_owner)

            relaxed_match = _parse_csv_bool(row.get("is_relaxed_correct"))
            if relaxed_match is None:
                relaxed_match = compare_owner_names_relaxed(predicted_owner, gold_owner)

            normalized_row["gold_owner"] = gold_owner
            normalized_row["predicted_owner"] = predicted_owner
            normalized_row["is_correct"] = strict_match
            normalized_row["is_relaxed_correct"] = relaxed_match
            normalized_row["error_message"] = row.get("error_message") or None
            normalized_row["status"] = derive_row_status(
                strict_match,
                relaxed_match,
                normalized_row["error_message"],
            )
            normalized_row["final_result"] = row.get("final_result") or None
            normalized_row["owner_candidate_summary"] = row.get("owner_candidate_summary") or None
            normalized_row["normalized_gold_owner"] = (
                row.get("normalized_gold_owner") or normalize_owner_name(gold_owner)
            )
            normalized_row["normalized_predicted_owner"] = (
                row.get("normalized_predicted_owner") or normalize_owner_name(predicted_owner)
            )
            normalized_row["relaxed_normalized_gold_owner"] = (
                row.get("relaxed_normalized_gold_owner") or normalize_owner_name_relaxed(gold_owner)
            )
            normalized_row["relaxed_normalized_predicted_owner"] = (
                row.get("relaxed_normalized_predicted_owner")
                or normalize_owner_name_relaxed(predicted_owner)
            )
            existing_rows[query_id] = normalized_row
    return existing_rows


def materialize_result_rows(
    selected_records: Sequence[WebsiteRecord],
    rows_by_query_id: Dict[str, Dict[str, object]],
) -> List[Dict[str, object]]:
    ordered_rows: List[Dict[str, object]] = []
    for record in selected_records:
        row = rows_by_query_id.get(record.website_id)
        if row is not None:
            ordered_rows.append(row)
    return ordered_rows


def build_path_trace_record_from_existing_row(
    row: Dict[str, object],
    path_trace_limit: Optional[int],
) -> Dict[str, object]:
    return {
        "query_id": row.get("query_id"),
        "split": row.get("split"),
        "gold_owner": row.get("gold_owner"),
        "predicted_owner": row.get("predicted_owner"),
        "status": row.get("status"),
        "error_message": row.get("error_message"),
        "query_domain": row.get("query_domain"),
        "query_ip": row.get("query_ip"),
        "query_input_id": row.get("query_input_id"),
        "query_city": row.get("query_city"),
        "retrieval_termination_policy": row.get("retrieval_termination_policy"),
        "query_context_mode": row.get("query_context_mode"),
        "bootstrap_meta_paths": parse_json_object(row.get("bootstrap_meta_paths"), []),
        "used_meta_paths": parse_json_object(row.get("used_meta_paths"), []),
        "dynamic_stop_reason": row.get("dynamic_stop_reason"),
        "retrieved_path_count": safe_int(row.get("retrieved_path_count")),
        "serialized_path_limit": path_trace_limit,
        "trace_source": "csv_preview_only",
        "dynamic_round_traces": [],
        "all_paths": parse_json_object(row.get("path_trace_preview"), []),
        "predicted_owner_paths": parse_json_object(
            row.get("predicted_owner_path_trace_preview"),
            [],
        ),
    }


def write_path_trace_jsonl(output_path: str | Path, rows: Sequence[Dict[str, object]]) -> None:
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            file.write("\n")


def load_existing_path_trace_rows(output_path: str | Path) -> Dict[str, Dict[str, object]]:
    output_file = Path(output_path)
    if not output_file.exists():
        return {}

    rows: Dict[str, Dict[str, object]] = {}
    with output_file.open("r", encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            query_id = str(row.get("query_id") or "").strip()
            if query_id:
                rows[query_id] = row
    return rows


def _parse_csv_bool(value: Optional[str]) -> Optional[bool]:
    normalized = normalize_owner_name(value)
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    return None


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    records = load_website_records(args.data)
    summary = summarize_records(records)
    print_dataset_summary(summary)

    eval_records = select_eval_records(
        records=records,
        query_ids=args.query_ids,
        query_splits=args.query_splits,
        max_queries=args.max_queries,
        shuffle_queries=args.shuffle_queries,
        sample_seed=args.sample_seed,
        query_input_field=args.query_input_field,
    )
    if not eval_records:
        raise ValueError("No evaluation queries were selected. Check --query-splits or --query-ids.")

    existing_rows_by_query_id: Dict[str, Dict[str, object]] = {}
    existing_path_trace_rows_by_query_id: Dict[str, Dict[str, object]] = {}
    if args.resume:
        if not args.output:
            raise ValueError("--resume requires --output so completed rows can be loaded.")
        existing_rows_by_query_id = load_existing_results(args.output, eval_records)
        if args.path_trace_output:
            existing_path_trace_rows_by_query_id = load_existing_path_trace_rows(
                args.path_trace_output
            )

    graph_build_started_at = time.perf_counter()
    kg = build_graph_from_records(
        records,
        hide_labels_for=args.hide_splits,
        build_html_similarity=not args.disable_html_similarity,
        input_identifier_field=args.query_input_field,
    )
    graph_build_elapsed_seconds = time.perf_counter() - graph_build_started_at
    graph_stats = kg.get_graph_stats()
    llm = create_llm(
        args.backend,
        args.provider,
        args.model,
        args.base_url,
        timeout_seconds=args.llm_timeout_seconds,
        max_retries=args.llm_max_retries,
        retry_backoff_seconds=args.llm_retry_backoff_seconds,
    )
    engine = MetaRAGEngine(
        kg=kg,
        llm=llm,
        disabled_meta_paths=args.disable_meta_paths,
        retrieval_termination_policy=args.retrieval_termination_policy,
        query_context_mode=args.query_context_mode,
        continue_on_empty_retrieval=args.continue_on_empty_retrieval,
    )

    if args.backend == "api" and not llm.has_configured_api_key():
        required_env_var = PROVIDER_API_KEY_ENV_VARS.get(args.provider, "API_KEY")
        raise ValueError(
            f"Missing API key for provider '{args.provider}'. "
            f"Please set {required_env_var} in the current shell before running evaluation."
        )

    print("[Evaluation Setup]")
    print(f"Dataset file: {args.data}")
    print(f"Query count: {len(eval_records)}")
    print(f"LLM-facing query input field: {args.query_input_field}")
    print(f"Query context mode: {args.query_context_mode}")
    print(
        "Query selection: "
        + (
            f"shuffled split order (seed={args.sample_seed})"
            if args.shuffle_queries and not args.query_ids
            else "dataset order"
        )
    )
    print(f"Hide splits: {tuple(args.hide_splits)}")
    print(f"LLM backend: {args.backend}")
    print(f"LLM provider: {args.provider}")
    print(f"LLM model: {llm.model_name}")
    print(f"Retrieval termination policy: {args.retrieval_termination_policy}")
    print(f"Continue on empty retrieval: {args.continue_on_empty_retrieval}")
    if args.backend == "api":
        print(f"LLM base URL: {llm.base_url}")
        print(f"LLM timeout (s): {llm.timeout_seconds}")
        print(f"LLM max retries: {llm.max_retries}")
        print(f"LLM retry backoff (s): {llm.retry_backoff_seconds}")
    print("[Graph Stats]")
    print(f"Graph build time (s): {graph_build_elapsed_seconds:.3f}")
    print(f"Graph nodes: {graph_stats['node_count']}")
    print(f"Graph edges: {graph_stats['edge_count']}")
    print(f"Graph node type counts: {graph_stats['node_type_counts']}")
    print(f"Graph relation counts: {graph_stats['relation_counts']}")
    print(f"Approx serialized graph size (bytes): {graph_stats['serialized_size_bytes']}")
    if args.resume:
        reusable_count = sum(
            1
            for record in eval_records
            if existing_rows_by_query_id.get(record.website_id, {}).get("status") != "error"
        )
        print(f"Reusable completed rows: {reusable_count}")

    result_rows_by_query_id: Dict[str, Dict[str, object]] = {}
    path_trace_rows_by_query_id: Dict[str, Dict[str, object]] = {}
    pending_records: List[WebsiteRecord] = []
    for record in eval_records:
        existing_row = existing_rows_by_query_id.get(record.website_id)
        if existing_row and existing_row.get("status") != "error":
            result_rows_by_query_id[record.website_id] = existing_row
            if args.path_trace_output:
                path_trace_rows_by_query_id[record.website_id] = (
                    existing_path_trace_rows_by_query_id.get(record.website_id)
                    or build_path_trace_record_from_existing_row(
                        existing_row,
                        path_trace_limit=args.path_trace_limit,
                    )
                )
            continue
        pending_records.append(record)

    print(f"Pending queries: {len(pending_records)}")
    for index, record in enumerate(pending_records, start=1):
        print(f"[Eval Progress] {index}/{len(pending_records)} query_id={record.website_id}")
        try:
            result = engine.identify(record.website_id)
            query_info = result.get("query_info") or {}
            predicted_owner = extract_final_owner_name(result["final_result"])
            is_correct = compare_owner_names(predicted_owner, record.owner_name)
            is_relaxed_correct = compare_owner_names_relaxed(predicted_owner, record.owner_name)
            reasoning_metrics = result.get("reasoning_metrics") or {}
            llm_metrics = result.get("llm_metrics") or {}
            llm_purpose_counts = llm_metrics.get("purpose_counts") or {}
            memory_paths = result.get("memory_paths") or []
            row_status = derive_row_status(is_correct, is_relaxed_correct, None)
            result_rows_by_query_id[record.website_id] = {
                "query_id": record.website_id,
                "split": record.split,
                "gold_owner": record.owner_name,
                "predicted_owner": predicted_owner,
                "is_correct": is_correct,
                "is_relaxed_correct": is_relaxed_correct,
                "status": row_status,
                "error_message": None,
                "query_url": record.url,
                "query_domain": record.domain,
                "query_ip": record.ip,
                "query_input_id": query_info.get("input_id") or record.website_id,
                "query_city": record.city,
                "retrieval_termination_policy": reasoning_metrics.get(
                    "retrieval_termination_policy"
                ),
                "query_context_mode": reasoning_metrics.get("query_context_mode"),
                "continue_on_empty_retrieval": reasoning_metrics.get(
                    "continue_on_empty_retrieval"
                ),
                "empty_retrieval_failure_count": reasoning_metrics.get(
                    "empty_retrieval_failure_count"
                ),
                "empty_retrieval_failures": json_dumps_compact(
                    reasoning_metrics.get("empty_retrieval_failures")
                ),
                "normalized_gold_owner": normalize_owner_name(record.owner_name),
                "normalized_predicted_owner": normalize_owner_name(predicted_owner),
                "relaxed_normalized_gold_owner": normalize_owner_name_relaxed(record.owner_name),
                "relaxed_normalized_predicted_owner": normalize_owner_name_relaxed(predicted_owner),
                "reasoning_mode": reasoning_metrics.get("reasoning_mode"),
                "bootstrap_meta_paths": json_dumps_compact(
                    reasoning_metrics.get("bootstrap_meta_paths")
                ),
                "used_meta_paths": json_dumps_compact(reasoning_metrics.get("used_meta_paths")),
                "bootstrap_retrieval_rounds": reasoning_metrics.get("bootstrap_retrieval_rounds"),
                "dynamic_decision_rounds": reasoning_metrics.get("dynamic_decision_rounds"),
                "dynamic_retrieval_rounds": reasoning_metrics.get("dynamic_retrieval_rounds"),
                "total_retrieval_rounds": reasoning_metrics.get("total_retrieval_rounds"),
                "dynamic_stop_reason": reasoning_metrics.get("dynamic_stop_reason"),
                "dynamic_retrieval_request_count": reasoning_metrics.get(
                    "dynamic_retrieval_request_count"
                ),
                "id_resolution_fallback_count": reasoning_metrics.get(
                    "id_resolution_fallback_count"
                ),
                "retrieved_path_count": reasoning_metrics.get("retrieved_path_count"),
                "requested_meta_path_counts": json_dumps_compact(
                    reasoning_metrics.get("requested_meta_path_counts")
                ),
                "retrieved_path_counts_by_meta_path": json_dumps_compact(
                    reasoning_metrics.get("retrieved_path_counts_by_meta_path")
                ),
                "query_self_candidate_found": reasoning_metrics.get("query_self_candidate_found"),
                "query_self_candidate_name": reasoning_metrics.get("query_self_candidate_name"),
                "consensus_fallback_applied": reasoning_metrics.get(
                    "consensus_fallback_applied"
                ),
                "query_self_identity_fallback_applied": reasoning_metrics.get(
                    "query_self_identity_fallback_applied"
                ),
                "owner_canonicalization_applied": reasoning_metrics.get(
                    "owner_canonicalization_applied"
                ),
                "query_elapsed_seconds": reasoning_metrics.get("elapsed_seconds"),
                "llm_call_count": llm_metrics.get("call_count"),
                "llm_dynamic_call_count": llm_purpose_counts.get("dynamic_retrieval", 0),
                "llm_identification_call_count": llm_purpose_counts.get(
                    "final_identification", 0
                ),
                "llm_elapsed_seconds": llm_metrics.get("total_elapsed_seconds"),
                "llm_prompt_tokens": llm_metrics.get("prompt_tokens"),
                "llm_completion_tokens": llm_metrics.get("completion_tokens"),
                "llm_total_tokens": llm_metrics.get("total_tokens"),
                "llm_token_tracked_call_count": llm_metrics.get("token_tracked_call_count"),
                "path_trace_preview": json_dumps_compact(
                    summarize_path_preview(memory_paths)
                ),
                "predicted_owner_path_trace_preview": json_dumps_compact(
                    summarize_path_preview(memory_paths, predicted_owner=predicted_owner)
                ),
                "owner_candidate_summary": result.get("owner_candidate_summary"),
                "final_result": result["final_result"],
            }
            if args.path_trace_output:
                path_trace_rows_by_query_id[record.website_id] = build_path_trace_record(
                    query_record=record,
                    predicted_owner=predicted_owner,
                    row_status=row_status,
                    error_message=None,
                    reasoning_metrics=reasoning_metrics,
                    memory_paths=memory_paths,
                    path_trace_limit=args.path_trace_limit,
                )
        except Exception as exc:
            print(f"[Eval Error] query_id={record.website_id} error={exc}")
            result_rows_by_query_id[record.website_id] = {
                "query_id": record.website_id,
                "split": record.split,
                "gold_owner": record.owner_name,
                "predicted_owner": None,
                "is_correct": None,
                "is_relaxed_correct": None,
                "status": "error",
                "error_message": str(exc),
                "query_url": record.url,
                "query_domain": record.domain,
                "query_ip": record.ip,
                "query_input_id": record.ip if args.query_input_field == "ip" and record.ip else record.website_id,
                "query_city": record.city,
                "retrieval_termination_policy": args.retrieval_termination_policy,
                "query_context_mode": args.query_context_mode,
                "continue_on_empty_retrieval": args.continue_on_empty_retrieval,
                "empty_retrieval_failure_count": None,
                "empty_retrieval_failures": None,
                "normalized_gold_owner": normalize_owner_name(record.owner_name),
                "normalized_predicted_owner": "",
                "relaxed_normalized_gold_owner": normalize_owner_name_relaxed(record.owner_name),
                "relaxed_normalized_predicted_owner": "",
                "reasoning_mode": None,
                "bootstrap_meta_paths": None,
                "used_meta_paths": None,
                "bootstrap_retrieval_rounds": None,
                "dynamic_decision_rounds": None,
                "dynamic_retrieval_rounds": None,
                "total_retrieval_rounds": None,
                "dynamic_stop_reason": None,
                "dynamic_retrieval_request_count": None,
                "id_resolution_fallback_count": None,
                "retrieved_path_count": None,
                "requested_meta_path_counts": None,
                "retrieved_path_counts_by_meta_path": None,
                "query_self_candidate_found": None,
                "query_self_candidate_name": None,
                "consensus_fallback_applied": None,
                "query_self_identity_fallback_applied": None,
                "owner_canonicalization_applied": None,
                "query_elapsed_seconds": None,
                "llm_call_count": None,
                "llm_dynamic_call_count": None,
                "llm_identification_call_count": None,
                "llm_elapsed_seconds": None,
                "llm_prompt_tokens": None,
                "llm_completion_tokens": None,
                "llm_total_tokens": None,
                "llm_token_tracked_call_count": None,
                "path_trace_preview": None,
                "predicted_owner_path_trace_preview": None,
                "owner_candidate_summary": None,
                "final_result": None,
            }
            if args.path_trace_output:
                path_trace_rows_by_query_id[record.website_id] = build_path_trace_record(
                    query_record=record,
                    predicted_owner=None,
                    row_status="error",
                    error_message=str(exc),
                    reasoning_metrics=None,
                    memory_paths=(),
                    path_trace_limit=args.path_trace_limit,
                )
            if args.stop_on_error:
                if args.output:
                    write_results_csv(
                        args.output,
                        materialize_result_rows(eval_records, result_rows_by_query_id),
                    )
                    print(f"[Output File] {args.output}")
                raise

        if args.output:
            write_results_csv(
                args.output,
                materialize_result_rows(eval_records, result_rows_by_query_id),
            )

    result_rows = materialize_result_rows(eval_records, result_rows_by_query_id)
    path_trace_rows = materialize_result_rows(eval_records, path_trace_rows_by_query_id)
    summary = summarize_results(result_rows)
    print("[Evaluation Summary]")
    print(f"Queries evaluated: {summary['num_queries']}")
    print(f"Successful queries: {summary['num_successful_queries']}")
    print(f"Error queries: {summary['num_error_queries']}")
    print(f"Labeled queries: {summary['num_labeled_queries']}")
    print(f"Correct predictions: {summary['num_correct']}")
    print(f"Relaxed correct predictions: {summary['num_relaxed_correct']}")
    if summary["accuracy"] is None:
        print("Strict accuracy: N/A")
    else:
        print(f"Strict accuracy: {summary['accuracy']:.3f}")
    if summary["relaxed_accuracy"] is None:
        print("Relaxed accuracy: N/A")
    else:
        print(f"Relaxed accuracy: {summary['relaxed_accuracy']:.3f}")
    print(f"None predictions: {summary['num_none_predictions']}")
    print(f"Split counts: {summary['split_counts']}")
    print(f"Split strict accuracy: {summary['split_accuracy']}")
    print(f"Split relaxed accuracy: {summary['split_relaxed_accuracy']}")
    print("[Reasoning Metrics]")
    print(f"Reasoning mode counts: {summary['reasoning_mode_counts']}")
    print(f"Dynamic stop reason counts: {summary['dynamic_stop_reason_counts']}")
    print(f"Dynamic retrieval round distribution: {summary['dynamic_retrieval_round_distribution']}")
    for rounds, count in summary["dynamic_retrieval_round_distribution"].items():
        percentage = summary["dynamic_retrieval_round_percentages"].get(rounds, 0.0)
        print(
            f"Queries with {rounds} dynamic retrieval round(s): {count} ({percentage:.1%})"
        )
    print(f"Retrieval round distribution: {summary['retrieval_round_distribution']}")
    for rounds, count in summary["retrieval_round_distribution"].items():
        percentage = summary["retrieval_round_percentages"].get(rounds, 0.0)
        print(f"Queries with {rounds} total retrieval round(s): {count} ({percentage:.1%})")
    print(f"Queries with zero retrieval rounds: {summary['zero_retrieval_queries']}")
    print(f"Queries with exactly one retrieval round: {summary['single_retrieval_queries']}")
    print(f"Queries with multiple retrieval rounds: {summary['multi_retrieval_queries']}")
    print(f"Meta-path query counts: {summary['meta_path_query_counts']}")
    print(f"Meta-path request counts: {summary['meta_path_request_counts']}")
    print(f"Retrieved path counts by meta-path: {summary['meta_path_retrieved_path_counts']}")
    print(f"ID resolution fallback count: {summary['id_resolution_fallback_count']}")
    print(f"Consensus fallback count: {summary['consensus_fallback_count']}")
    print(f"Query self fallback count: {summary['query_self_fallback_count']}")
    print(f"Owner canonicalization count: {summary['owner_canonicalization_count']}")
    print("[LLM Metrics]")
    print(f"LLM total elapsed seconds: {summary['llm_total_elapsed_seconds']:.3f}")
    print(f"LLM average elapsed seconds per successful query: {summary['llm_average_elapsed_seconds']:.3f}")
    print(f"Query total elapsed seconds: {summary['query_total_elapsed_seconds']:.3f}")
    print(f"Query average elapsed seconds per successful query: {summary['query_average_elapsed_seconds']:.3f}")
    print(f"Token-tracked queries: {summary['llm_token_tracked_queries']}")
    print(f"LLM prompt tokens: {summary['llm_prompt_tokens']}")
    print(f"LLM completion tokens: {summary['llm_completion_tokens']}")
    print(f"LLM total tokens: {summary['llm_total_tokens']}")
    print(f"LLM average total tokens per token-tracked query: {summary['llm_average_total_tokens']}")

    print("[Per-Query Results]")
    for row in result_rows:
        if row.get("status") == "error":
            status = "ERROR"
        elif row["is_correct"] is True:
            status = "OK"
        elif row["is_relaxed_correct"] is True:
            status = "RELAXED_OK"
        elif row["is_correct"] is False:
            status = "MISS"
        else:
            status = "N/A"
        print_console_safe(
            "Query {query_id} | split={split} | status={status} | gold={gold} | predicted={predicted}".format(
                query_id=row["query_id"],
                split=row["split"],
                status=status,
                gold=row["gold_owner"] or "None",
                predicted=row["predicted_owner"] or "None",
            )
        )
        if row.get("status") == "error" and row.get("error_message"):
            print(f"  Error: {row['error_message']}")

    if args.output:
        print(f"[Output File] {args.output}")
    if args.path_trace_output:
        write_path_trace_jsonl(args.path_trace_output, path_trace_rows)
        print(f"[Path Trace Output] {args.path_trace_output}")
    if args.metrics_output:
        metrics_payload = {
            "dataset_file": args.data,
            "query_count": len(eval_records),
            "shuffle_queries": args.shuffle_queries,
            "sample_seed": args.sample_seed,
            "query_input_field": args.query_input_field,
            "query_context_mode": args.query_context_mode,
            "disabled_meta_paths": list(args.disable_meta_paths),
            "retrieval_termination_policy": args.retrieval_termination_policy,
            "hide_splits": list(args.hide_splits),
            "llm_backend": args.backend,
            "llm_provider": args.provider,
            "llm_model": llm.model_name,
            "llm_base_url": llm.base_url if args.backend == "api" else None,
            "path_trace_output": args.path_trace_output,
            "path_trace_limit": args.path_trace_limit,
            "graph_build_elapsed_seconds": graph_build_elapsed_seconds,
            "graph_stats": graph_stats,
            "evaluation_summary": summary,
        }
        metrics_output_path = Path(args.metrics_output)
        metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_output_path.write_text(
            json.dumps(metrics_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[Metrics Output] {args.metrics_output}")


if __name__ == "__main__":
    main()
