from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a human-readable flow report for non-strict-correct MetaRAG cases."
    )
    parser.add_argument("--csv", required=True, help="Evaluation CSV output path.")
    parser.add_argument(
        "--paths",
        required=True,
        help="Path trace JSONL output path produced during evaluation.",
    )
    parser.add_argument("--output", required=True, help="Markdown report output path.")
    parser.add_argument(
        "--path-limit",
        type=int,
        default=3,
        help="Maximum number of predicted/gold paths to show per case.",
    )
    return parser


def normalize_owner_key(text: Optional[str]) -> str:
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", str(text)).casefold()
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def parse_json_field(value: Optional[str], default):
    if value in (None, "", "None"):
        return default
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return default


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_path_rows(path: Path) -> Dict[str, Dict[str, object]]:
    rows: Dict[str, Dict[str, object]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            query_id = str(obj.get("query_id") or "").strip()
            if query_id:
                rows[query_id] = obj
    return rows


def classify_case(row: Dict[str, str], trace: Dict[str, object]) -> str:
    status = row.get("status") or ""
    if status == "error":
        return "接口/超时错误"

    is_correct = row.get("is_correct") == "True"
    is_relaxed_correct = row.get("is_relaxed_correct") == "True"
    if not is_correct and is_relaxed_correct:
        return "名称规范化或别名差异"

    gold_owner = row.get("gold_owner") or ""
    predicted_owner = row.get("predicted_owner") or ""
    used_meta_paths = parse_json_field(row.get("used_meta_paths"), [])
    stop_reason = row.get("dynamic_stop_reason") or ""
    all_paths = list(trace.get("all_paths") or [])
    predicted_paths = list(trace.get("predicted_owner_paths") or [])

    normalized_gold = normalize_owner_key(gold_owner)
    gold_paths = [
        path
        for path in all_paths
        if normalize_owner_key(path.get("target_owner")) == normalized_gold
    ]

    if gold_paths and predicted_paths:
        return "正确 owner 已出现在检索证据中，但排序/早停偏向了其他候选"
    if "m6" in used_meta_paths:
        return "ASN 级证据过粗，叠加同域名证据后被成员机构/租户吸附"
    if any("same primary domain:" in str(path.get("path_description") or "") for path in predicted_paths):
        return "共享 prefix/ASN 网络中的成员机构域名证据过强，压过了底层网络 owner"
    if stop_reason == "retrieval_returned_no_paths":
        return "继续检索没有拿到新路径，只能基于不完整证据停下"
    if stop_reason in {"bootstrap_owner_candidates_found", "top_k_converged"}:
        return "过早收敛在当前候选集合上，候选稳定但 owner 语义并不正确"
    return "候选 owner 语义与数据集标签定义不一致"


def flow_lines_for_case(
    row: Dict[str, str],
    trace: Dict[str, object],
    path_limit: int,
) -> List[str]:
    lines: List[str] = []
    used_meta_paths = parse_json_field(row.get("used_meta_paths"), [])
    bootstrap_meta_paths = trace.get("bootstrap_meta_paths") or parse_json_field(
        row.get("bootstrap_meta_paths"), []
    )
    predicted_paths = list(trace.get("predicted_owner_paths") or [])
    all_paths = list(trace.get("all_paths") or [])
    normalized_gold = normalize_owner_key(row.get("gold_owner"))
    gold_paths = [
        path
        for path in all_paths
        if normalize_owner_key(path.get("target_owner")) == normalized_gold
    ]

    lines.append(
        f"query [{row.get('query_id')}] -> bootstrap {bootstrap_meta_paths} -> used {used_meta_paths}"
    )
    if predicted_paths:
        for path in predicted_paths[:path_limit]:
            lines.append(
                "  -> predicted owner path: "
                f"{path.get('path_description')} -> "
                f"{path.get('target_owner')} "
                f"(website={path.get('target_website_id')})"
            )
    else:
        lines.append("  -> predicted owner path: none captured")

    if gold_paths:
        for path in gold_paths[:path_limit]:
            lines.append(
                "  -> gold owner path: "
                f"{path.get('path_description')} -> "
                f"{path.get('target_owner')} "
                f"(website={path.get('target_website_id')})"
            )
    else:
        lines.append("  -> gold owner path: not present in saved path preview")

    lines.append(
        f"  -> stop reason: {row.get('dynamic_stop_reason') or trace.get('dynamic_stop_reason') or 'unknown'}"
    )
    lines.append(
        f"  -> final: predicted [{row.get('predicted_owner')}] vs gold [{row.get('gold_owner')}]"
    )
    return lines


def summarize_counts(rows: Iterable[Dict[str, str]]) -> Dict[str, int]:
    counter = Counter()
    for row in rows:
        status = row.get("status") or ""
        if status == "error":
            counter["error"] += 1
        elif row.get("is_correct") == "True":
            counter["strict_ok"] += 1
        elif row.get("is_relaxed_correct") == "True":
            counter["relaxed_only"] += 1
        else:
            counter["strict_miss"] += 1
    return dict(counter)


def generate_markdown(
    csv_rows: List[Dict[str, str]],
    path_rows: Dict[str, Dict[str, object]],
    path_limit: int,
) -> str:
    non_strict_rows = [
        row
        for row in csv_rows
        if row.get("status") == "error" or row.get("is_correct") != "True"
    ]
    category_counts = Counter()
    stop_reason_counts = Counter()
    meta_path_counts = Counter()

    case_sections: List[str] = []
    for index, row in enumerate(non_strict_rows, start=1):
        query_id = row.get("query_id") or ""
        trace = path_rows.get(query_id, {})
        category = classify_case(row, trace)
        category_counts[category] += 1
        stop_reason = row.get("dynamic_stop_reason") or trace.get("dynamic_stop_reason") or "error"
        stop_reason_counts[stop_reason] += 1
        used_meta_paths = tuple(parse_json_field(row.get("used_meta_paths"), []))
        meta_path_counts[used_meta_paths] += 1

        section_lines = [
            f"## {index}. {query_id}",
            f"- Status: `{row.get('status')}`",
            f"- Gold owner: `{row.get('gold_owner')}`",
            f"- Predicted owner: `{row.get('predicted_owner')}`",
            f"- Query domain: `{row.get('query_domain')}`",
            f"- Used meta paths: `{row.get('used_meta_paths')}`",
            f"- Stop reason: `{stop_reason}`",
            f"- Likely cause: {category}",
            "- Flow:",
        ]
        section_lines.extend(f"  - {line}" for line in flow_lines_for_case(row, trace, path_limit))

        error_message = row.get("error_message") or trace.get("error_message")
        if error_message:
            section_lines.append(f"- Error message: `{error_message}`")

        case_sections.append("\n".join(section_lines))

    header_lines = [
        "# IPDB Error Flow Report",
        "",
        "## Summary",
        f"- Total rows: `{len(csv_rows)}`",
        f"- Non-strict-correct rows in this report: `{len(non_strict_rows)}`",
        f"- Breakdown: `{summarize_counts(csv_rows)}`",
        f"- Category counts: `{dict(category_counts)}`",
        f"- Stop reason counts within non-strict-correct rows: `{dict(stop_reason_counts)}`",
        f"- Meta-path combo counts within non-strict-correct rows: `{ {str(k): v for k, v in meta_path_counts.items()} }`",
        "",
        "## Case Flows",
        "",
    ]
    return "\n".join(header_lines + case_sections) + "\n"


def main() -> None:
    args = build_argument_parser().parse_args()
    csv_path = Path(args.csv)
    paths_path = Path(args.paths)
    output_path = Path(args.output)

    csv_rows = read_csv_rows(csv_path)
    path_rows = read_path_rows(paths_path)
    markdown = generate_markdown(csv_rows, path_rows, path_limit=args.path_limit)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown, encoding="utf-8")
    print(f"[Output File] {output_path}")


if __name__ == "__main__":
    main()
