import argparse
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from config import DEFAULT_HIDDEN_SPLITS, META_PATH_TO_LABEL
from dataset import (
    INPUT_IDENTIFIER_FIELDS,
    WebsiteRecord,
    build_graph_from_records,
    load_website_records,
)
from scorer import calculate_path_score


META_PATH_ORDER = ("m1", "m2", "m3", "m4", "m5", "m6")
RELAXED_OWNER_STOPWORDS = {
    "co",
    "com",
    "company",
    "corp",
    "corporation",
    "group",
    "inc",
    "in",
    "india",
    "limited",
    "llc",
    "ltd",
    "pvt",
    "private",
    "services",
    "service",
    "the",
}
NETWORK_REASON_TERMS = (
    "ip",
    "asn",
    "bgp",
    "prefix",
    "c-block",
    "c block",
    "geolocat",
    "city",
    "location",
    "infrastructure",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Offline diagnostics for MetaRAG path selection. For each evaluated query, "
            "force-retrieve m1-m6 and report which paths were available, which contained "
            "the gold owner, and which available evidence the LLM did not request."
        )
    )
    parser.add_argument("--data", required=True, help="Dataset used for evaluation.")
    parser.add_argument("--results", required=True, help="Per-query evaluation CSV.")
    parser.add_argument(
        "--path-trace",
        default=None,
        help="Optional JSONL path trace file produced by evaluate_metarag.py.",
    )
    parser.add_argument(
        "--hide-splits",
        nargs="*",
        default=list(DEFAULT_HIDDEN_SPLITS),
        help="Splits whose owner labels are hidden in the diagnostic KG.",
    )
    parser.add_argument(
        "--query-input-field",
        choices=INPUT_IDENTIFIER_FIELDS,
        default="website_id",
        help="Input identifier mode used by the evaluation run.",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="Output prefix. Defaults to the result CSV stem.",
    )
    parser.add_argument(
        "--path-preview-limit",
        type=int,
        default=5,
        help="Number of top candidate owners/paths retained per query and meta-path.",
    )
    parser.add_argument(
        "--disable-html-similarity",
        action="store_true",
        help="Build the diagnostic KG without HTML similarity edges.",
    )
    return parser.parse_args()


def clean_text(value: object) -> str:
    return str(value or "").strip()


def normalize_owner_name(value: object) -> str:
    normalized = unicodedata.normalize("NFKC", clean_text(value)).casefold()
    return " ".join(normalized.split())


def normalize_owner_name_relaxed(value: object) -> str:
    normalized = normalize_owner_name(value)
    if not normalized:
        return ""

    normalized = normalized.replace("&", " and ")
    normalized = unicodedata.normalize("NFKD", normalized)
    tokens = []
    for raw_token in re.split(r"\s+", normalized):
        compact = "".join(character for character in raw_token if character.isalnum())
        if compact and compact not in RELAXED_OWNER_STOPWORDS:
            tokens.append(compact)
    return " ".join(tokens)


def compact_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", normalize_owner_name(value))


def token_set(value: object) -> set:
    return {
        token
        for token in normalize_owner_name_relaxed(value).split()
        if token and token not in RELAXED_OWNER_STOPWORDS
    }


def owner_exact_match(left: object, right: object) -> bool:
    return bool(normalize_owner_name(left)) and normalize_owner_name(left) == normalize_owner_name(right)


def owner_relaxed_match(left: object, right: object) -> bool:
    left_key = normalize_owner_name_relaxed(left)
    right_key = normalize_owner_name_relaxed(right)
    if not left_key or not right_key:
        return left_key == right_key
    return left_key == right_key or left_key in right_key or right_key in left_key


def parse_json_field(value: object, default):
    if value in (None, "", "None"):
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(str(value))
    except (TypeError, json.JSONDecodeError):
        return default


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl_rows(path: Optional[Path]) -> List[Dict[str, object]]:
    if not path or not path.exists():
        return []
    rows: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_request_counts(
    result_row: Dict[str, str],
    trace_row: Optional[Dict[str, object]],
) -> Tuple[Counter, Optional[str]]:
    counts: Counter = Counter()
    first_requested: Optional[str] = None

    if trace_row:
        for round_trace in trace_row.get("dynamic_round_traces") or []:
            for request in round_trace.get("parsed_requests") or []:
                meta_path = clean_text(request.get("meta_path"))
                if not meta_path:
                    continue
                counts[meta_path] += 1
                if first_requested is None:
                    first_requested = meta_path

    if not counts:
        parsed = parse_json_field(result_row.get("requested_meta_path_counts"), {})
        if isinstance(parsed, dict):
            for meta_path, count in parsed.items():
                try:
                    int_count = int(count)
                except (TypeError, ValueError):
                    int_count = 0
                if int_count > 0:
                    counts[str(meta_path)] += int_count
        used_paths = parse_json_field(result_row.get("used_meta_paths"), [])
        if first_requested is None and isinstance(used_paths, list) and used_paths:
            first_requested = clean_text(used_paths[0]) or None

    return counts, first_requested


def query_text_contains_owner(owner_name: object, *values: object) -> bool:
    owner_key = compact_key(owner_name)
    if not owner_key or len(owner_key) < 3:
        return False
    haystack = compact_key(" ".join(clean_text(value) for value in values))
    return bool(haystack) and owner_key in haystack


def final_reason_mentions_network(final_result: object) -> bool:
    normalized = normalize_owner_name(final_result)
    return any(term in normalized for term in NETWORK_REASON_TERMS)


def serialize_path_preview(paths: Sequence[object], limit: int) -> List[Dict[str, object]]:
    rows = []
    for path in paths:
        rows.append(
            {
                "target_website_id": getattr(path, "end_website_id", None),
                "target_owner": getattr(path, "owner_name", None),
                "path_score": round(calculate_path_score(getattr(path, "segments", ()) or ()), 3),
                "path_description": getattr(path, "description", None),
                "website_hops": list(getattr(path, "website_hops", ()) or ()),
            }
        )
    rows.sort(
        key=lambda item: (
            -float(item.get("path_score") or 0.0),
            str(item.get("target_owner") or ""),
            str(item.get("target_website_id") or ""),
        )
    )
    return rows[:limit]


def summarize_owner_candidates(paths: Sequence[object], limit: int) -> List[Dict[str, object]]:
    grouped: Dict[str, Dict[str, object]] = {}
    for path in paths:
        owner_name = clean_text(getattr(path, "owner_name", ""))
        owner_key = normalize_owner_name(owner_name) or "__hidden_owner__"
        score = calculate_path_score(getattr(path, "segments", ()) or ())
        entry = grouped.setdefault(
            owner_key,
            {
                "owner_name": owner_name,
                "path_count": 0,
                "target_websites": set(),
                "total_score": 0.0,
                "best_score": 0.0,
                "sample_website_ids": [],
                "sample_descriptions": [],
            },
        )
        entry["path_count"] = int(entry["path_count"]) + 1
        entry["target_websites"].add(getattr(path, "end_website_id", None))
        entry["total_score"] = float(entry["total_score"]) + score
        entry["best_score"] = max(float(entry["best_score"]), score)
        website_id = getattr(path, "end_website_id", None)
        if website_id and website_id not in entry["sample_website_ids"]:
            entry["sample_website_ids"].append(website_id)
        description = getattr(path, "description", None)
        if description and description not in entry["sample_descriptions"]:
            entry["sample_descriptions"].append(description)

    candidates = []
    for entry in grouped.values():
        target_websites = sorted(
            website_id for website_id in entry["target_websites"] if website_id
        )
        candidates.append(
            {
                "owner_name": entry["owner_name"],
                "path_count": entry["path_count"],
                "target_website_count": len(target_websites),
                "best_score": round(float(entry["best_score"]), 3),
                "total_score": round(float(entry["total_score"]), 3),
                "sample_website_ids": entry["sample_website_ids"][:limit],
                "sample_descriptions": entry["sample_descriptions"][:limit],
            }
        )
    candidates.sort(
        key=lambda item: (
            -int(bool(item.get("owner_name"))),
            -float(item.get("total_score") or 0.0),
            str(item.get("owner_name") or ""),
        )
    )
    return candidates[:limit]


def diagnose_meta_path(
    kg,
    query_id: str,
    gold_owner: str,
    meta_path: str,
    request_count: int,
    first_requested_meta_path: Optional[str],
    preview_limit: int,
) -> Dict[str, object]:
    paths = kg.retrieve_paths(query_id, meta_path)
    visible_paths = [path for path in paths if clean_text(getattr(path, "owner_name", ""))]
    exact_gold_paths = [
        path for path in visible_paths if owner_exact_match(getattr(path, "owner_name", ""), gold_owner)
    ]
    relaxed_gold_paths = [
        path
        for path in visible_paths
        if owner_relaxed_match(getattr(path, "owner_name", ""), gold_owner)
    ]
    distinct_visible_owners = {
        normalize_owner_name(getattr(path, "owner_name", ""))
        for path in visible_paths
        if clean_text(getattr(path, "owner_name", ""))
    }
    return {
        "meta_path": meta_path,
        "path_label": META_PATH_TO_LABEL.get(meta_path, meta_path),
        "requested": request_count > 0,
        "request_count": request_count,
        "first_requested": first_requested_meta_path == meta_path,
        "path_count": len(paths),
        "visible_owner_path_count": len(visible_paths),
        "hidden_or_unlabeled_path_count": len(paths) - len(visible_paths),
        "distinct_visible_owner_count": len(distinct_visible_owners),
        "gold_owner_path_count_exact": len(exact_gold_paths),
        "gold_owner_path_count_relaxed": len(relaxed_gold_paths),
        "gold_owner_present_exact": bool(exact_gold_paths),
        "gold_owner_present_relaxed": bool(relaxed_gold_paths),
        "top_owner_candidates": summarize_owner_candidates(paths, preview_limit),
        "top_paths": serialize_path_preview(paths, preview_limit),
    }


def label_relation_category(gold_owner: object, predicted_owner: object) -> str:
    if compact_key(gold_owner) and compact_key(gold_owner) == compact_key(predicted_owner):
        return "surface_form_compact_match"
    gold_tokens = token_set(gold_owner)
    predicted_tokens = token_set(predicted_owner)
    if gold_tokens and predicted_tokens and (gold_tokens <= predicted_tokens or predicted_tokens <= gold_tokens):
        return "granularity_or_suffix_overlap"
    if gold_tokens and predicted_tokens and gold_tokens & predicted_tokens:
        return "partial_token_overlap"
    return "disjoint_or_brand_parent_mismatch"


def classify_evidence_source(
    result_row: Dict[str, str],
    record: Optional[WebsiteRecord],
    requested_meta_paths: Sequence[str],
    availability_by_meta_path: Dict[str, Dict[str, object]],
) -> str:
    reasoning_mode = clean_text(result_row.get("reasoning_mode"))
    selected = set(requested_meta_paths)

    if reasoning_mode == "llm_direct" and not selected:
        domain = record.domain if record else result_row.get("query_domain")
        html = record.html_text if record else ""
        url = record.url if record else result_row.get("query_url")
        gold = result_row.get("gold_owner")
        predicted = result_row.get("predicted_owner")
        if query_text_contains_owner(gold, domain, html, url) or query_text_contains_owner(
            predicted, domain, html, url
        ):
            return "direct_by_domain_html"
        if final_reason_mentions_network(result_row.get("final_result")):
            return "direct_by_ip_geo"
        return "direct_no_obvious_query_signal"

    if not selected:
        return "retrieval_no_recorded_request"
    if any(
        bool(availability_by_meta_path.get(meta_path, {}).get("path_count"))
        for meta_path in selected
    ) is False:
        return "retrieval_failed_no_paths"
    if any(
        bool(availability_by_meta_path.get(meta_path, {}).get("gold_owner_present_relaxed"))
        for meta_path in selected
    ):
        if result_row.get("status") == "miss":
            return "retrieval_gold_present_but_final_wrong"
        return "retrieval_used_gold_support"
    if any(
        bool(availability_by_meta_path.get(meta_path, {}).get("gold_owner_present_relaxed"))
        for meta_path in META_PATH_ORDER
        if meta_path not in selected
    ):
        return "retrieval_missed_available_gold_path"
    if selected == {"m1"}:
        return "retrieval_m1_domain"
    if selected == {"m2"}:
        return "retrieval_m2_html"
    if selected == {"m1", "m2"}:
        return "retrieval_m1_m2_domain_html"
    return "retrieval_mixed_meta_paths"


def classify_error(
    result_row: Dict[str, str],
    requested_meta_paths: Sequence[str],
    availability_by_meta_path: Dict[str, Dict[str, object]],
) -> Tuple[str, List[str]]:
    status = clean_text(result_row.get("status"))
    if status == "ok":
        return "correct", []
    if status == "relaxed_ok":
        return "surface_or_relaxed_correct", ["strict_surface_mismatch"]
    if status == "error":
        return "runtime_error", [clean_text(result_row.get("error_message"))]

    flags: List[str] = []
    relation_category = label_relation_category(
        result_row.get("gold_owner"), result_row.get("predicted_owner")
    )
    flags.append(relation_category)

    requested = set(requested_meta_paths)
    gold_any = any(
        bool(stats.get("gold_owner_present_relaxed"))
        for stats in availability_by_meta_path.values()
    )
    gold_requested = any(
        bool(availability_by_meta_path.get(meta_path, {}).get("gold_owner_present_relaxed"))
        for meta_path in requested
    )
    gold_unrequested = any(
        bool(availability_by_meta_path.get(meta_path, {}).get("gold_owner_present_relaxed"))
        for meta_path in META_PATH_ORDER
        if meta_path not in requested
    )
    requested_no_paths = requested and not any(
        bool(availability_by_meta_path.get(meta_path, {}).get("path_count"))
        for meta_path in requested
    )

    if gold_requested:
        flags.append("gold_available_in_requested_paths")
    if gold_unrequested:
        flags.append("gold_available_only_or_also_in_unrequested_paths")
    if not gold_any:
        flags.append("gold_not_available_in_any_meta_path")

    if relation_category == "surface_form_compact_match":
        return "surface_form_compact_match", flags

    if clean_text(result_row.get("reasoning_mode")) == "llm_direct" and not requested:
        if gold_any:
            return "direct_answer_ignored_available_gold_path", flags
        return "direct_answer_no_graph_gold_evidence", flags

    if gold_requested:
        return "retrieval_gold_present_but_final_wrong", flags
    if gold_unrequested:
        return "retrieval_missed_available_gold_path", flags
    if requested_no_paths:
        return "retrieval_failed_no_paths", flags
    if requested:
        return "retrieval_gold_missing_from_selected_paths", flags
    return "miss_without_recorded_retrieval", flags


def flatten_meta_path_columns(prefix: str, availability: Dict[str, object]) -> Dict[str, object]:
    return {
        f"{prefix}_path_count": availability.get("path_count"),
        f"{prefix}_visible_owner_path_count": availability.get("visible_owner_path_count"),
        f"{prefix}_distinct_visible_owner_count": availability.get("distinct_visible_owner_count"),
        f"{prefix}_gold_present_exact": availability.get("gold_owner_present_exact"),
        f"{prefix}_gold_present_relaxed": availability.get("gold_owner_present_relaxed"),
        f"{prefix}_requested": availability.get("requested"),
        f"{prefix}_request_count": availability.get("request_count"),
        f"{prefix}_first_requested": availability.get("first_requested"),
    }


def build_diagnostics(
    data_path: Path,
    results_path: Path,
    path_trace_path: Optional[Path],
    hide_splits: Sequence[str],
    query_input_field: str,
    build_html_similarity: bool,
    path_preview_limit: int,
) -> Dict[str, object]:
    records = load_website_records(data_path)
    records_by_id = {record.website_id: record for record in records}
    kg = build_graph_from_records(
        records,
        hide_labels_for=hide_splits,
        build_html_similarity=build_html_similarity,
        input_identifier_field=query_input_field,
    )

    result_rows = read_csv_rows(results_path)
    trace_rows = read_jsonl_rows(path_trace_path)
    trace_by_query_id = {
        clean_text(row.get("query_id")): row
        for row in trace_rows
        if clean_text(row.get("query_id"))
    }

    per_query_rows: List[Dict[str, object]] = []
    per_query_details: List[Dict[str, object]] = []
    path_summary: Dict[str, Counter] = {meta_path: Counter() for meta_path in META_PATH_ORDER}
    request_counts: Counter = Counter()
    first_request_counts: Counter = Counter()
    error_category_counts: Counter = Counter()
    evidence_source_counts: Counter = Counter()
    label_relation_counts: Counter = Counter()
    unselected_gold_counts: Counter = Counter()
    miss_unselected_gold_counts: Counter = Counter()
    direct_miss_unselected_gold_counts: Counter = Counter()
    retrieval_miss_unselected_gold_counts: Counter = Counter()
    gold_availability_status_counts: Dict[str, Counter] = defaultdict(Counter)

    for result_row in result_rows:
        query_id = clean_text(result_row.get("query_id"))
        record = records_by_id.get(query_id)
        trace_row = trace_by_query_id.get(query_id)
        request_counter, first_requested = extract_request_counts(result_row, trace_row)
        requested_meta_paths = sorted(
            meta_path for meta_path, count in request_counter.items() if count > 0
        )
        for meta_path, count in request_counter.items():
            request_counts[meta_path] += count
        if first_requested:
            first_request_counts[first_requested] += 1

        availability_by_meta_path: Dict[str, Dict[str, object]] = {}
        for meta_path in META_PATH_ORDER:
            availability = diagnose_meta_path(
                kg=kg,
                query_id=query_id,
                gold_owner=clean_text(result_row.get("gold_owner")),
                meta_path=meta_path,
                request_count=int(request_counter.get(meta_path, 0)),
                first_requested_meta_path=first_requested,
                preview_limit=path_preview_limit,
            )
            availability_by_meta_path[meta_path] = availability

            stats = path_summary[meta_path]
            path_count = int(availability["path_count"])
            visible_owner_path_count = int(availability["visible_owner_path_count"])
            if path_count > 0:
                stats["queries_with_paths"] += 1
            if visible_owner_path_count > 0:
                stats["queries_with_visible_owner_paths"] += 1
            if availability["gold_owner_present_exact"]:
                stats["queries_with_gold_owner_exact"] += 1
            if availability["gold_owner_present_relaxed"]:
                stats["queries_with_gold_owner_relaxed"] += 1
            if availability["requested"]:
                stats["requested_queries"] += 1
            if availability["first_requested"]:
                stats["first_requested_queries"] += 1
            if availability["requested"] and path_count > 0:
                stats["requested_queries_with_paths"] += 1
            if availability["requested"] and availability["gold_owner_present_relaxed"]:
                stats["requested_queries_with_gold_owner_relaxed"] += 1
            if (not availability["requested"]) and path_count > 0:
                stats["unrequested_queries_with_paths"] += 1
            if (not availability["requested"]) and availability["gold_owner_present_relaxed"]:
                stats["unrequested_queries_with_gold_owner_relaxed"] += 1
                unselected_gold_counts[meta_path] += 1
            if availability["requested"] and path_count == 0:
                stats["requested_queries_without_paths"] += 1
            stats["total_path_count"] += path_count
            stats["total_visible_owner_path_count"] += visible_owner_path_count
            stats["total_request_count"] += int(availability["request_count"])

        available_meta_paths = [
            meta_path
            for meta_path, availability in availability_by_meta_path.items()
            if int(availability["path_count"]) > 0
        ]
        gold_meta_paths_exact = [
            meta_path
            for meta_path, availability in availability_by_meta_path.items()
            if availability["gold_owner_present_exact"]
        ]
        gold_meta_paths_relaxed = [
            meta_path
            for meta_path, availability in availability_by_meta_path.items()
            if availability["gold_owner_present_relaxed"]
        ]
        unselected_gold_meta_paths = [
            meta_path for meta_path in gold_meta_paths_relaxed if meta_path not in requested_meta_paths
        ]
        selected_gold_meta_paths = [
            meta_path for meta_path in gold_meta_paths_relaxed if meta_path in requested_meta_paths
        ]
        row_status = clean_text(result_row.get("status")) or "unknown"
        gold_any_available = bool(gold_meta_paths_relaxed)
        if gold_any_available:
            gold_availability_status_counts[row_status]["gold_available_any_path"] += 1
        else:
            gold_availability_status_counts[row_status]["gold_unavailable_all_paths"] += 1
        if selected_gold_meta_paths:
            gold_availability_status_counts[row_status]["gold_available_requested_path"] += 1
        if unselected_gold_meta_paths:
            gold_availability_status_counts[row_status]["gold_available_unrequested_path"] += 1
            if row_status == "miss":
                for meta_path in unselected_gold_meta_paths:
                    miss_unselected_gold_counts[meta_path] += 1
                    if clean_text(result_row.get("reasoning_mode")) == "llm_direct":
                        direct_miss_unselected_gold_counts[meta_path] += 1
                    else:
                        retrieval_miss_unselected_gold_counts[meta_path] += 1
        evidence_source = classify_evidence_source(
            result_row=result_row,
            record=record,
            requested_meta_paths=requested_meta_paths,
            availability_by_meta_path=availability_by_meta_path,
        )
        error_category, error_flags = classify_error(
            result_row=result_row,
            requested_meta_paths=requested_meta_paths,
            availability_by_meta_path=availability_by_meta_path,
        )
        label_relation = label_relation_category(
            result_row.get("gold_owner"),
            result_row.get("predicted_owner"),
        )
        evidence_source_counts[evidence_source] += 1
        error_category_counts[error_category] += 1
        label_relation_counts[label_relation] += 1

        metadata = record.metadata if record else {}
        csv_row: Dict[str, object] = {
            "query_id": query_id,
            "query_input_id": result_row.get("query_input_id"),
            "split": result_row.get("split"),
            "status": result_row.get("status"),
            "gold_owner": result_row.get("gold_owner"),
            "predicted_owner": result_row.get("predicted_owner"),
            "query_domain": result_row.get("query_domain"),
            "query_ip": result_row.get("query_ip"),
            "query_city": result_row.get("query_city"),
            "reasoning_mode": result_row.get("reasoning_mode"),
            "dynamic_stop_reason": result_row.get("dynamic_stop_reason"),
            "dynamic_retrieval_rounds": result_row.get("dynamic_retrieval_rounds"),
            "requested_meta_paths": ";".join(requested_meta_paths),
            "first_requested_meta_path": first_requested or "",
            "available_meta_paths": ";".join(available_meta_paths),
            "gold_meta_paths_exact": ";".join(gold_meta_paths_exact),
            "gold_meta_paths_relaxed": ";".join(gold_meta_paths_relaxed),
            "selected_gold_meta_paths": ";".join(selected_gold_meta_paths),
            "unselected_gold_meta_paths": ";".join(unselected_gold_meta_paths),
            "evidence_source_category": evidence_source,
            "primary_error_category": error_category,
            "label_relation_category": label_relation,
            "error_flags": ";".join(flag for flag in error_flags if flag),
            "same_owner_train_anchor_fields": metadata.get("same_owner_train_anchor_fields", ""),
            "owner_group_size": metadata.get("owner_group_size", ""),
            "owner_train_count": metadata.get("owner_train_count", ""),
            "owner_test_count": metadata.get("owner_test_count", ""),
        }
        for meta_path in META_PATH_ORDER:
            csv_row.update(flatten_meta_path_columns(meta_path, availability_by_meta_path[meta_path]))
        per_query_rows.append(csv_row)

        per_query_details.append(
            {
                **csv_row,
                "requested_meta_path_counts": dict(sorted(request_counter.items())),
                "availability_by_meta_path": availability_by_meta_path,
            }
        )

    query_count = len(result_rows)
    meta_path_summary = {}
    summary_stat_keys = (
        "queries_with_paths",
        "queries_with_visible_owner_paths",
        "queries_with_gold_owner_exact",
        "queries_with_gold_owner_relaxed",
        "requested_queries",
        "first_requested_queries",
        "requested_queries_with_paths",
        "requested_queries_with_gold_owner_relaxed",
        "unrequested_queries_with_paths",
        "unrequested_queries_with_gold_owner_relaxed",
        "requested_queries_without_paths",
        "total_path_count",
        "total_visible_owner_path_count",
        "total_request_count",
    )
    for meta_path in META_PATH_ORDER:
        stats = path_summary[meta_path]
        stats_dict = {key: int(stats.get(key, 0)) for key in summary_stat_keys}
        meta_path_summary[meta_path] = {
            **stats_dict,
            "path_label": META_PATH_TO_LABEL.get(meta_path, meta_path),
            "coverage_rate": stats["queries_with_paths"] / query_count if query_count else None,
            "visible_owner_coverage_rate": (
                stats["queries_with_visible_owner_paths"] / query_count if query_count else None
            ),
            "gold_owner_relaxed_rate": (
                stats["queries_with_gold_owner_relaxed"] / query_count if query_count else None
            ),
            "requested_rate": stats["requested_queries"] / query_count if query_count else None,
            "avg_paths_per_query": stats["total_path_count"] / query_count if query_count else None,
        }

    return {
        "data_file": str(data_path),
        "results_file": str(results_path),
        "path_trace_file": str(path_trace_path) if path_trace_path else None,
        "hide_splits": list(hide_splits),
        "query_input_field": query_input_field,
        "query_count": query_count,
        "status_counts": dict(Counter(row.get("status") for row in result_rows)),
        "reasoning_mode_counts": dict(Counter(row.get("reasoning_mode") for row in result_rows)),
        "requested_meta_path_counts": dict(sorted(request_counts.items())),
        "first_requested_meta_path_counts": dict(sorted(first_request_counts.items())),
        "meta_path_summary": meta_path_summary,
        "unselected_gold_meta_path_counts": dict(sorted(unselected_gold_counts.items())),
        "miss_unselected_gold_meta_path_counts": dict(sorted(miss_unselected_gold_counts.items())),
        "direct_miss_unselected_gold_meta_path_counts": dict(
            sorted(direct_miss_unselected_gold_counts.items())
        ),
        "retrieval_miss_unselected_gold_meta_path_counts": dict(
            sorted(retrieval_miss_unselected_gold_counts.items())
        ),
        "gold_availability_status_counts": {
            status: dict(sorted(counter.items()))
            for status, counter in sorted(gold_availability_status_counts.items())
        },
        "evidence_source_category_counts": dict(sorted(evidence_source_counts.items())),
        "primary_error_category_counts": dict(sorted(error_category_counts.items())),
        "label_relation_category_counts": dict(sorted(label_relation_counts.items())),
        "per_query_rows": per_query_rows,
        "per_query_details": per_query_details,
    }


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_rate(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.2f}%"


def render_markdown(summary: Dict[str, object]) -> str:
    lines = [
        "# Path Availability Diagnostics",
        "",
        "## Overview",
        f"- Queries: {summary['query_count']}",
        f"- Status counts: {summary['status_counts']}",
        f"- Reasoning modes: {summary['reasoning_mode_counts']}",
        f"- Requested meta paths: {summary['requested_meta_path_counts']}",
        f"- First requested meta paths: {summary['first_requested_meta_path_counts']}",
        f"- Unselected gold meta paths: {summary['unselected_gold_meta_path_counts']}",
        f"- Miss-only unselected gold meta paths: {summary['miss_unselected_gold_meta_path_counts']}",
        "",
        "## Meta-path Availability",
        "| Meta-path | Label | Has paths | Visible-owner paths | Gold owner available | Requested | Unselected gold | Avg paths/query |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    meta_path_summary = summary["meta_path_summary"]
    unselected_gold_counts = Counter(summary["unselected_gold_meta_path_counts"])
    for meta_path in META_PATH_ORDER:
        stats = meta_path_summary[meta_path]
        lines.append(
            "| {meta_path} | {label} | {has_paths} ({has_rate}) | {visible} ({visible_rate}) | "
            "{gold} ({gold_rate}) | {requested} ({requested_rate}) | {unselected_gold} | {avg:.2f} |".format(
                meta_path=meta_path,
                label=stats["path_label"],
                has_paths=stats.get("queries_with_paths", 0),
                has_rate=format_rate(stats.get("coverage_rate")),
                visible=stats.get("queries_with_visible_owner_paths", 0),
                visible_rate=format_rate(stats.get("visible_owner_coverage_rate")),
                gold=stats.get("queries_with_gold_owner_relaxed", 0),
                gold_rate=format_rate(stats.get("gold_owner_relaxed_rate")),
                requested=stats.get("requested_queries", 0),
                requested_rate=format_rate(stats.get("requested_rate")),
                unselected_gold=unselected_gold_counts.get(meta_path, 0),
                avg=float(stats.get("avg_paths_per_query") or 0.0),
            )
        )

    lines.extend(["", "## Evidence Source Categories"])
    for category, count in summary["evidence_source_category_counts"].items():
        lines.append(f"- {category}: {count}")

    lines.extend(["", "## Error Categories"])
    for category, count in summary["primary_error_category_counts"].items():
        lines.append(f"- {category}: {count}")

    lines.extend(["", "## Gold Availability By Status"])
    for status, counts in summary["gold_availability_status_counts"].items():
        lines.append(f"- {status}: {counts}")

    lines.extend(["", "## Label Relation Categories"])
    for category, count in summary["label_relation_category_counts"].items():
        lines.append(f"- {category}: {count}")

    miss_rows = [
        row for row in summary["per_query_rows"] if clean_text(row.get("status")) == "miss"
    ]
    lines.extend(["", "## Misses"])
    for row in miss_rows:
        lines.append(
            "- {query_id} input={query_input_id} domain={query_domain} | gold={gold_owner} | "
            "pred={predicted_owner} | error={primary_error_category} | evidence={evidence_source_category}".format(
                **row
            )
        )
        lines.append(
            "  requested={requested_meta_paths} available={available_meta_paths} "
            "gold={gold_meta_paths_relaxed} unselected_gold={unselected_gold_meta_paths}".format(
                **row
            )
        )
    return "\n".join(lines) + "\n"


def write_outputs(output_prefix: Path, summary: Dict[str, object]) -> None:
    csv_path = output_prefix.with_name(output_prefix.name + "_path_diagnostics.csv")
    json_path = output_prefix.with_name(output_prefix.name + "_path_diagnostics.json")
    md_path = output_prefix.with_name(output_prefix.name + "_path_diagnostics.md")

    per_query_rows = summary.pop("per_query_rows")
    write_csv(csv_path, per_query_rows)
    summary["per_query_rows_file"] = str(csv_path)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown({**summary, "per_query_rows": per_query_rows}), encoding="utf-8")

    print(f"[Path Diagnostics CSV] {csv_path}")
    print(f"[Path Diagnostics JSON] {json_path}")
    print(f"[Path Diagnostics Markdown] {md_path}")


def main() -> None:
    args = parse_args()
    results_path = Path(args.results)
    output_prefix = Path(args.output_prefix) if args.output_prefix else results_path.with_suffix("")
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    summary = build_diagnostics(
        data_path=Path(args.data),
        results_path=results_path,
        path_trace_path=Path(args.path_trace) if args.path_trace else None,
        hide_splits=args.hide_splits,
        query_input_field=args.query_input_field,
        build_html_similarity=not args.disable_html_similarity,
        path_preview_limit=max(0, args.path_preview_limit),
    )
    write_outputs(output_prefix, summary)


if __name__ == "__main__":
    main()
