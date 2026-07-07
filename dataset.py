from __future__ import annotations

import csv
import ipaddress
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse

from config import DEFAULT_HIDDEN_SPLITS, DEFAULT_QUERY_SPLIT_PRIORITY, SUPPORTED_DATA_SUFFIXES
from knowledge_graph import MetaRAGGraph


INPUT_IDENTIFIER_FIELDS = ("website_id", "ip")


COMMON_COMPOUND_SUFFIXES = {
    "ac.cn",
    "ac.jp",
    "co.jp",
    "co.uk",
    "com.cn",
    "com.hk",
    "edu.cn",
    "ed.jp",
    "gov.cn",
    "go.jp",
    "gr.jp",
    "lg.jp",
    "net.cn",
    "ne.jp",
    "org.cn",
    "or.jp",
}


@dataclass
class WebsiteRecord:
    website_id: str
    url: str
    html_text: Optional[str] = None
    domain: Optional[str] = None
    ip: Optional[str] = None
    asn: Optional[str] = None
    bgp_prefix: Optional[str] = None
    c_block: Optional[str] = None
    city: Optional[str] = None
    country: Optional[str] = None
    owner_id: Optional[str] = None
    owner_name: Optional[str] = None
    owner_tags: Tuple[str, ...] = ()
    split: str = "unspecified"
    metadata: Dict[str, Any] = field(default_factory=dict)


def load_website_records(path: str | Path) -> List[WebsiteRecord]:
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {dataset_path}")

    suffix = dataset_path.suffix.lower()
    if suffix not in SUPPORTED_DATA_SUFFIXES:
        raise ValueError(
            f"Unsupported dataset format {suffix}. Supported formats: {', '.join(SUPPORTED_DATA_SUFFIXES)}"
        )

    if suffix == ".json":
        raw_records = _load_json_records(dataset_path)
    elif suffix == ".jsonl":
        raw_records = _load_jsonl_records(dataset_path)
    else:
        raw_records = _load_tabular_records(dataset_path)

    return [normalize_record(raw_record, index=index) for index, raw_record in enumerate(raw_records)]


def build_graph_from_records(
    records: Sequence[WebsiteRecord],
    hide_labels_for: Iterable[str] = DEFAULT_HIDDEN_SPLITS,
    build_html_similarity: bool = True,
    input_identifier_field: str = "website_id",
) -> MetaRAGGraph:
    if input_identifier_field not in INPUT_IDENTIFIER_FIELDS:
        allowed = ", ".join(INPUT_IDENTIFIER_FIELDS)
        raise ValueError(
            f"Unsupported input identifier field {input_identifier_field!r}. "
            f"Expected one of: {allowed}"
        )

    hidden_splits = {normalize_split_name(split) for split in hide_labels_for}
    kg = MetaRAGGraph()

    for record in records:
        expose_owner = record.split not in hidden_splits
        kg.add_website(
            w_id=record.website_id,
            url=record.url,
            html_text=record.html_text,
            domain=record.domain,
            ip=record.ip,
            asn=record.asn,
            bgp_prefix=record.bgp_prefix,
            c_block=record.c_block,
            city=record.city,
            country=record.country,
            owner_id=record.owner_id if expose_owner else None,
            owner_name=record.owner_name if expose_owner else None,
            owner_tags=record.owner_tags if expose_owner else (),
            input_id=resolve_record_input_identifier(record, input_identifier_field),
        )

    if build_html_similarity:
        kg.build_html_similarity_edges()

    return kg


def resolve_record_input_identifier(record: WebsiteRecord, field_name: str) -> str:
    if field_name == "ip" and record.ip:
        return record.ip
    return record.website_id


def summarize_records(records: Sequence[WebsiteRecord]) -> Dict[str, Any]:
    split_counter = Counter(record.split for record in records)
    labeled_count = sum(1 for record in records if record.owner_name)
    html_count = sum(1 for record in records if record.html_text)
    ip_count = sum(1 for record in records if record.ip)
    domain_count = sum(1 for record in records if record.domain)
    return {
        "num_records": len(records),
        "split_counts": dict(sorted(split_counter.items())),
        "labeled_records": labeled_count,
        "records_with_html": html_count,
        "records_with_ip": ip_count,
        "records_with_domain": domain_count,
    }


def select_query_ids(
    records: Sequence[WebsiteRecord],
    preferred_splits: Sequence[str] = DEFAULT_QUERY_SPLIT_PRIORITY,
) -> List[str]:
    selected_ids: List[str] = []
    seen_ids = set()

    for split in preferred_splits:
        normalized_split = normalize_split_name(split)
        for record in records:
            if record.split != normalized_split or record.website_id in seen_ids:
                continue
            selected_ids.append(record.website_id)
            seen_ids.add(record.website_id)

    for record in records:
        if record.website_id not in seen_ids:
            selected_ids.append(record.website_id)
            seen_ids.add(record.website_id)

    return selected_ids


def normalize_record(raw_record: Mapping[str, Any], index: int) -> WebsiteRecord:
    url = clean_optional_text(
        pick_first(raw_record, "url", "website", "website_url", "web_url", "page_url")
    )
    website_id = clean_optional_text(
        pick_first(raw_record, "website_id", "id", "w_id", "site_id")
    )
    html_text = clean_optional_text(
        pick_first(
            raw_record,
            "html_text",
            "html",
            "webpage_text",
            "page_text",
            "content",
            "text",
        )
    )
    ip = clean_optional_text(pick_first(raw_record, "ip", "ip_address", "host_ip"))
    parsed_host = parse_host_from_url(url)
    if not ip and parsed_host and is_ip_address(parsed_host):
        ip = parsed_host

    raw_domain = clean_optional_text(
        pick_first(raw_record, "primary_domain", "raw_domain", "domain", "domain_name")
    )
    domain = normalize_domain_value(raw_domain)
    if not domain:
        domain = infer_primary_domain(url)

    asn = clean_optional_text(pick_first(raw_record, "asn", "as_number"))
    bgp_prefix = clean_optional_text(
        pick_first(raw_record, "bgp_prefix", "prefix", "ip_prefix")
    )
    c_block = clean_optional_text(
        pick_first(raw_record, "c_block", "ip_c_block", "cblock", "ip_block")
    )
    if not c_block and ip:
        c_block = MetaRAGGraph.extract_c_block(ip)

    split = normalize_split_name(pick_first(raw_record, "split", "set", "subset", "partition"))
    owner_name = clean_optional_text(
        pick_first(
            raw_record,
            "owner_name",
            "owner",
            "label",
            "owner_label",
            "org",
            "organization",
            "org_name",
        )
    )
    owner_id = clean_optional_text(pick_first(raw_record, "owner_id"))
    owner_tags = normalize_owner_tags(pick_first(raw_record, "owner_tags", "tags", "owner_tag"))
    city = clean_optional_text(pick_first(raw_record, "city", "location_city"))
    country = clean_optional_text(pick_first(raw_record, "country", "location_country"))

    if not website_id:
        website_id = infer_website_id(url=url, ip=ip, index=index)

    if not url:
        url = website_id

    known_keys = {
        "website_id",
        "id",
        "w_id",
        "site_id",
        "url",
        "website",
        "website_url",
        "web_url",
        "page_url",
        "html_text",
        "html",
        "webpage_text",
        "page_text",
        "content",
        "text",
        "primary_domain",
        "domain",
        "domain_name",
        "asn",
        "as_number",
        "bgp_prefix",
        "prefix",
        "ip_prefix",
        "ip",
        "ip_address",
        "host_ip",
        "c_block",
        "ip_c_block",
        "cblock",
        "ip_block",
        "city",
        "location_city",
        "country",
        "location_country",
        "owner_name",
        "owner",
        "label",
        "owner_label",
        "org",
        "organization",
        "org_name",
        "owner_id",
        "owner_tags",
        "tags",
        "owner_tag",
        "split",
        "set",
        "subset",
        "partition",
    }
    metadata = {key: value for key, value in raw_record.items() if key not in known_keys}

    return WebsiteRecord(
        website_id=website_id,
        url=url,
        html_text=html_text,
        domain=domain,
        ip=ip,
        asn=asn,
        bgp_prefix=bgp_prefix,
        c_block=c_block,
        city=city,
        country=country,
        owner_id=owner_id,
        owner_name=owner_name,
        owner_tags=owner_tags,
        split=split,
        metadata=metadata,
    )


def infer_website_id(url: Optional[str], ip: Optional[str], index: int) -> str:
    parsed = urlparse(add_scheme_if_missing(url)) if url else None
    if parsed and parsed.hostname:
        host = parsed.hostname.lower()
        port = parsed.port
        if port:
            return f"{host}-{port}"
        return host
    if ip:
        return ip
    return f"website-{index + 1}"


def infer_primary_domain(url: Optional[str]) -> Optional[str]:
    host = parse_host_from_url(url)
    if not host or is_ip_address(host):
        return None

    return infer_primary_domain_from_host(host)


def infer_primary_domain_from_host(host: str) -> Optional[str]:
    if not host or is_ip_address(host):
        return None

    normalized_host = host.lower().strip().strip(".")
    if not normalized_host:
        return None

    host_parts = [part for part in normalized_host.split(".") if part]
    if len(host_parts) <= 2:
        return normalized_host

    if (
        len(host_parts[-1]) == 2
        and host_parts[-2] in {"ac", "co", "com", "edu", "gov", "net", "org"}
        and len(host_parts) >= 3
    ):
        return ".".join(host_parts[-3:])

    suffix = ".".join(host_parts[-2:])
    if suffix in COMMON_COMPOUND_SUFFIXES and len(host_parts) >= 3:
        return ".".join(host_parts[-3:])
    return ".".join(host_parts[-2:])


def normalize_domain_value(value: Optional[str]) -> Optional[str]:
    host = parse_host_from_url(value) or clean_optional_text(value)
    if not host or is_ip_address(host):
        return None
    return infer_primary_domain_from_host(host)


def parse_host_from_url(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    parsed = urlparse(add_scheme_if_missing(url))
    return parsed.hostname


def add_scheme_if_missing(url: Optional[str]) -> str:
    if not url:
        return ""
    return url if "://" in url else f"http://{url}"


def is_ip_address(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return False


def normalize_owner_tags(raw_tags: Any) -> Tuple[str, ...]:
    if raw_tags is None:
        return ()
    if isinstance(raw_tags, (list, tuple, set)):
        values = [str(item).strip() for item in raw_tags if str(item).strip()]
        return tuple(dict.fromkeys(values))

    tag_text = str(raw_tags).strip()
    if not tag_text:
        return ()

    separators = [",", ";", "|", "/"]
    normalized_text = tag_text
    for separator in separators[1:]:
        normalized_text = normalized_text.replace(separator, separators[0])
    values = [item.strip() for item in normalized_text.split(separators[0]) if item.strip()]
    return tuple(dict.fromkeys(values))


def normalize_split_name(value: Any) -> str:
    normalized = clean_optional_text(value)
    return normalized.lower() if normalized else "unspecified"


def clean_optional_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "nan"}:
        return None
    return text


def pick_first(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] not in (None, ""):
            return mapping[key]
    return None


def _load_json_records(path: Path) -> List[Mapping[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("records", "items", "websites", "data"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
    raise ValueError(f"JSON dataset must be a list or contain a list under records/items/websites/data: {path}")


def _load_jsonl_records(path: Path) -> List[Mapping[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}: {exc}") from exc
    return records


def _load_tabular_records(path: Path) -> List[Mapping[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
        reader = csv.DictReader(file, delimiter=delimiter)
        return list(reader)
