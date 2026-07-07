from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data"
SAMPLE_DIR = REPO_ROOT / "sample"


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV file has no header row: {path}")
        return list(reader)


def write_csv_rows(
    path: Path, fieldnames: Sequence[str], rows: Iterable[Dict[str, object]]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_jsonl_rows(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_text(value: Optional[str]) -> str:
    return (value or "").strip()


def build_url(domain: str, website_id: str) -> str:
    return f"http://{domain}" if domain else website_id


def parse_token_label_line(line: str) -> Tuple[str, str]:
    parts = line.rsplit(maxsplit=1)
    if len(parts) == 1:
        return parts[0], "O"
    return parts[0], parts[1]


def parse_annotated_blocks(path: Path) -> Dict[str, Dict[str, object]]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()

    parsed: Dict[str, Dict[str, object]] = {}
    current_id: Optional[str] = None
    tokens: List[str] = []
    labels: List[str] = []

    def flush_current() -> None:
        nonlocal current_id, tokens, labels
        if not current_id:
            return
        parsed[current_id] = {
            "tokens": tuple(tokens),
            "labels": tuple(labels),
            "text": detokenize(tokens),
            "org_spans": tuple(extract_org_spans(tokens, labels)),
        }
        current_id = None
        tokens = []
        labels = []

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            flush_current()
            continue
        if line.startswith("IMGID:"):
            flush_current()
            current_id = line
            continue

        token, label = parse_token_label_line(line)
        tokens.append(token)
        labels.append(label)

    flush_current()
    return parsed


def detokenize(tokens: Sequence[str]) -> str:
    if not tokens:
        return ""

    text = " ".join(tokens)
    text = re.sub(r"\s+([,.;:!?%)\]\}])", r"\1", text)
    text = re.sub(r"([(\[\{#/])\s+", r"\1", text)
    text = re.sub(r"\s+(-)\s+", r" \1 ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_org_spans(tokens: Sequence[str], labels: Sequence[str]) -> List[str]:
    spans: List[str] = []
    current_tokens: List[str] = []

    for token, label in zip(tokens, labels):
        if label == "B-ORG":
            if current_tokens:
                spans.append(detokenize(current_tokens))
            current_tokens = [token]
        elif label == "I-ORG":
            if current_tokens:
                current_tokens.append(token)
            else:
                current_tokens = [token]
        else:
            if current_tokens:
                spans.append(detokenize(current_tokens))
                current_tokens = []

    if current_tokens:
        spans.append(detokenize(current_tokens))

    cleaned_spans = []
    for span in spans:
        normalized = normalize_text(span)
        if normalized:
            cleaned_spans.append(normalized)
    return cleaned_spans


def choose_primary_owner(org_spans: Sequence[str]) -> Optional[str]:
    if not org_spans:
        return None

    counts = Counter(org_spans)
    ranked = sorted(
        counts.items(),
        key=lambda item: (-item[1], -len(item[0].split()), org_spans.index(item[0])),
    )
    return ranked[0][0]


def build_split_map(sample_dir: Path) -> Dict[str, str]:
    split_map: Dict[str, str] = {}
    for split_name in ("train", "dev", "test"):
        parsed = parse_annotated_blocks(sample_dir / split_name)
        for website_id in parsed:
            split_map[website_id] = split_name
    return split_map


def merge_oner_dataset(
    base_rows: Sequence[Dict[str, str]],
    text_data: Dict[str, Dict[str, object]],
    split_map: Dict[str, str],
    geo_data: Dict[str, Dict[str, str]],
) -> List[Dict[str, object]]:
    merged_rows: List[Dict[str, object]] = []

    for row in base_rows:
        website_id = normalize_text(row.get("website_id") or row.get("id"))
        domain = normalize_text(row.get("normalized_domain") or row.get("domain"))
        ip = normalize_text(row.get("resolved_ip"))
        geo = geo_data.get(ip, {})
        text_info = text_data.get(website_id, {})

        org_spans = list(text_info.get("org_spans", ()))
        primary_owner = choose_primary_owner(org_spans)

        merged_rows.append(
            {
                "website_id": website_id,
                "url": build_url(domain=domain, website_id=website_id),
                "html_text": normalize_text(text_info.get("text")),
                "domain": domain,
                "ip": ip,
                "c_block": normalize_text(row.get("c_block")),
                "asn": normalize_text(row.get("asn")),
                "bgp_prefix": normalize_text(row.get("bgp_prefix")),
                "continent": normalize_text(geo.get("continent")),
                "country": normalize_text(geo.get("country")),
                "city": normalize_text(geo.get("city")),
                "lat": normalize_text(geo.get("lat")),
                "lon": normalize_text(geo.get("lon")),
                "owner_name": primary_owner or "",
                "owner_candidates": "; ".join(dict.fromkeys(org_spans)),
                "owner_span_count": len(org_spans),
                "split": split_map.get(website_id, "unspecified"),
                "resolution_status": normalize_text(row.get("resolution_status")),
                "resolution_error": normalize_text(row.get("resolution_error")),
                "geo_comment": normalize_text(geo.get("comment")),
                "geo_raw_result": normalize_text(geo.get("raw_result")),
                "text_source": "oner_ocr_text",
            }
        )

    return merged_rows


def index_geo_rows(rows: Sequence[Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    indexed: Dict[str, Dict[str, str]] = {}
    for row in rows:
        ip = normalize_text(row.get("resolved_ip"))
        if not ip:
            continue
        indexed[ip] = dict(row)
    return indexed


def summarize_rows(rows: Sequence[Dict[str, object]]) -> None:
    total = len(rows)
    with_ip = sum(1 for row in rows if row.get("ip"))
    with_geo = sum(1 for row in rows if row.get("city") or row.get("country"))
    with_text = sum(1 for row in rows if row.get("html_text"))
    with_owner = sum(1 for row in rows if row.get("owner_name"))
    split_counts = Counter(str(row.get("split", "unspecified")) for row in rows)

    print(f"Prepared rows: {total}")
    print(f"Rows with IP: {with_ip}")
    print(f"Rows with geo: {with_geo}")
    print(f"Rows with text: {with_text}")
    print(f"Rows with owner span: {with_owner}")
    print(f"Split counts: {dict(sorted(split_counts.items()))}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare an ONER-derived dataset that is easier to use for the MetaRAG prototype."
    )
    parser.add_argument(
        "--base-csv",
        default=str(DATA_DIR / "domain_enriched.csv"),
        help="Base CSV with resolved IPs and network metadata.",
    )
    parser.add_argument(
        "--geo-csv",
        default=str(DATA_DIR / "resolved_ip_geo.csv"),
        help="Geo mapping CSV keyed by resolved_ip.",
    )
    parser.add_argument(
        "--text-file",
        default=str(DATA_DIR / "text.txt"),
        help="ONER text annotation file.",
    )
    parser.add_argument(
        "--sample-dir",
        default=str(SAMPLE_DIR),
        help="Directory containing sample/train, sample/dev, sample/test.",
    )
    parser.add_argument(
        "--output-csv",
        default=str(DATA_DIR / "oner_metarag_ready.csv"),
        help="Output CSV file.",
    )
    parser.add_argument(
        "--output-jsonl",
        default=str(DATA_DIR / "oner_metarag_ready.jsonl"),
        help="Output JSONL file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    base_rows = read_csv_rows(Path(args.base_csv))
    geo_rows = read_csv_rows(Path(args.geo_csv))
    text_data = parse_annotated_blocks(Path(args.text_file))
    split_map = build_split_map(Path(args.sample_dir))
    geo_data = index_geo_rows(geo_rows)

    merged_rows = merge_oner_dataset(
        base_rows=base_rows,
        text_data=text_data,
        split_map=split_map,
        geo_data=geo_data,
    )

    fieldnames = list(merged_rows[0].keys()) if merged_rows else []
    write_csv_rows(Path(args.output_csv), fieldnames, merged_rows)
    write_jsonl_rows(Path(args.output_jsonl), merged_rows)

    summarize_rows(merged_rows)
    print(f"Output CSV: {args.output_csv}")
    print(f"Output JSONL: {args.output_jsonl}")


if __name__ == "__main__":
    main()
