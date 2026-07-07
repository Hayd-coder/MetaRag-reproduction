from __future__ import annotations

import argparse
import re
import sys
import time
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from config import (
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_BACKEND,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_LLM_MODEL,
    DEFAULT_HIDDEN_SPLITS,
    DEFAULT_LLM_MAX_RETRIES,
    DEFAULT_LLM_RETRY_BACKOFF_SECONDS,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    DEFAULT_QUERY_SPLIT_PRIORITY,
    MAX_REASONING_STEPS,
    MAX_RELATED_WEBSITES,
    PATH_LABEL_TO_META_PATH,
    PROVIDER_DEFAULT_MODELS,
)
from dataset import (
    INPUT_IDENTIFIER_FIELDS,
    build_graph_from_records,
    load_website_records,
    select_query_ids,
    summarize_records,
)
from knowledge_graph import MetaRAGGraph
from llm_reasoner import MetaRAG_LLM
from scorer import get_top_k_websites


RETRIEVAL_REQUEST_PATTERN = re.compile(
    r"\{?\s*ID\s*[:=]\s*(?P<id>[^,;}\n]+)\s*[,;]\s*Path\s*[:=]\s*"
    r"(?P<path>[^};\n]+?)\s*\}?(?=,|;|\n|$)",
    flags=re.IGNORECASE,
)
META_PATH_ORDER = ("m1", "m2", "m3", "m4", "m5", "m6")
META_PATH_PROMPT_ORDER = ("m2", "m1", "m3", "m4", "m5", "m6")
RETRIEVAL_TERMINATION_POLICIES = ("llm", "heuristic", "paper")
QUERY_CONTEXT_MODES = ("full", "input-only", "paper-ip-key")
META_PATH_PROMPT_LABELS = {
    "m1": "same primary domain",
    "m2": "similar webpage content",
    "m3": "same IP C-block",
    "m4": "same IP-geolocated city",
    "m5": "same BGP prefix",
    "m6": "same ASN",
}
KNOWN_OWNER_PATTERN = re.compile(
    r"The owner of this (?:website|record) is\s+\[(?P<owner>.+?)\]\.",
    flags=re.IGNORECASE,
)
OWNER_TAG_PATTERN = re.compile(
    r"The owner'?s tags are\s+\[(?P<tags>.+?)\]\.",
    flags=re.IGNORECASE,
)


def print_console_safe(value: object) -> None:
    text = str(value)
    try:
        print(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        sys.stdout.buffer.write((text + "\n").encode(encoding, errors="replace"))
        sys.stdout.flush()
FINAL_OWNER_PATTERN = re.compile(
    r"Owner Name:\s*(?P<owner>.*?)(?:;|\n|$)",
    flags=re.IGNORECASE,
)
OWNER_TAGS_PATTERN = re.compile(
    r"Tags:\s*(?P<tags>.*?)(?:;|\n|$)",
    flags=re.IGNORECASE,
)
QUERY_SELF_IDENTITY_PATTERNS = (
    (
        "query webpage copyright text",
        3.5,
        re.compile(
            r"(?:copyright|©)\s*(?:\d{4}(?:\s*[-/]\s*\d{4})?)?\s*(?P<name>[^|]{2,100}?)"
            r"(?:\s*(?:all rights reserved|credits|powered by|built with)|[.|]|$)",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "query webpage welcome text",
        3.25,
        re.compile(r"welcome to\s+(?P<name>[^|.]{2,100})", flags=re.IGNORECASE),
    ),
    (
        "query webpage about text",
        3.0,
        re.compile(r"about\s+(?P<name>[^|.]{2,100})", flags=re.IGNORECASE),
    ),
    (
        "query webpage self-description",
        3.0,
        re.compile(
            r"(?P<name>[A-Z0-9][^|.]{1,100}?)\s+"
            r"(?:is|are|aims at|offers|providing|presents|presenting|has been|website offers|provides|(?:devotedly\s+)?trains|brings)\b",
            flags=re.IGNORECASE,
        ),
    ),
)
DIRECT_IDENTITY_ASSOCIATION_PREFIXES = (
    "same primary domain:",
    "similar webpage content:",
    "query webpage",
)
WEAK_INFRASTRUCTURE_ASSOCIATION_PREFIXES = (
    "same ip c-block:",
    "same ip-geolocated city:",
    "same bgp prefix:",
    "same asn:",
)
OWNER_RELAXED_STOPWORDS = {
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
    "service",
    "services",
    "uk",
    "us",
}
OWNER_GENERIC_PREFIX_PATTERNS = (
    r"^why should i sign up to\s+",
    r"^all\s+",
    r"^find your local\s+",
    r"^photography studio [a-z ]+\s+",
    r"^development company .*? consider\s+",
    r"^for eighteen years,\s+",
    r"^design by\s+",
    r"^thank you\s+",
    r"^@+\s*",
)
OWNER_GENERIC_SUFFIX_PATTERNS = (
    r"\s+this year\??$",
    r"\s+resources$",
    r"\s+florist$",
    r"\s+[\-–—]?\s*photographers?\s+[a-z ]+$",
    r"\s+[\-–—]?\s*direct from the developer$",
    r"\s+contact:.*$",
    r"\s+info\s*@.*$",
)
OWNER_COMPANY_SUFFIX_PATTERN = re.compile(
    r"\b(?:ltd|limited|llc|inc|corp|corporation|pvt|private|group|agency|services?|co)\b",
    flags=re.IGNORECASE,
)


def normalize_path_label(path_label: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", path_label.lower()).strip()


def extract_path_mentions(
    response_text: str,
    allowed_meta_paths: Sequence[str],
) -> List[str]:
    normalized_response = normalize_path_label(response_text)
    mentioned_meta_paths: List[str] = []
    for path_label, meta_path in sorted(
        PATH_LABEL_TO_META_PATH.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        if meta_path not in allowed_meta_paths or meta_path in mentioned_meta_paths:
            continue
        normalized_label = normalize_path_label(path_label)
        if re.search(rf"\b{re.escape(normalized_label)}\b", normalized_response):
            mentioned_meta_paths.append(meta_path)
    return mentioned_meta_paths


def parse_llm_retrieval_requests(
    response_text: str,
    allowed_meta_paths: Optional[Sequence[str]] = None,
) -> List[Tuple[str, str]]:
    if not response_text:
        return []

    allowed_set = set(allowed_meta_paths or META_PATH_ORDER)
    requests = []
    for match in RETRIEVAL_REQUEST_PATTERN.finditer(response_text):
        website_id = match.group("id").strip()
        normalized_path = normalize_path_label(match.group("path").strip().rstrip("."))
        meta_path = PATH_LABEL_TO_META_PATH.get(normalized_path)
        if meta_path and meta_path in allowed_set:
            requests.append((website_id, meta_path))
    return requests


def filter_meta_paths(
    meta_paths: Sequence[str],
    disabled_meta_paths: Sequence[str],
) -> Tuple[str, ...]:
    disabled_set = {meta_path for meta_path in disabled_meta_paths if meta_path}
    return tuple(
        meta_path
        for meta_path in meta_paths
        if meta_path and meta_path not in disabled_set
    )


def increment_meta_path_counter(counter: Counter, paths) -> None:
    for path in paths:
        for segment in getattr(path, "segments", ()):
            counter[segment.meta_path] += 1


def merge_paths_from_step(query_id, memory_paths, current_paths):
    merged_paths = set(memory_paths)
    history_by_endpoint: Dict[str, List[object]] = {}
    for path in memory_paths:
        history_by_endpoint.setdefault(path.end_website_id, []).append(path)

    for path in current_paths:
        if path.start_website_id == query_id:
            merged_paths.add(path)
            continue

        for prefix_path in history_by_endpoint.get(path.start_website_id, []):
            extended_path = prefix_path.extend(path)
            if extended_path is not None and extended_path.end_website_id != query_id:
                merged_paths.add(extended_path)

    return sorted(merged_paths, key=lambda item: (item.end_website_id, item.description))


def build_evidence_items(
    kg: MetaRAGGraph,
    ranked_candidates: Sequence[Dict[str, object]],
) -> List[Dict[str, object]]:
    evidence_items = []
    for candidate in ranked_candidates:
        website_id = candidate["website_id"]
        website_info = kg.get_website_info(website_id)
        path_descriptions = sorted({path.description for path in candidate["paths"]})
        evidence_items.append(
            {
                "website_id": website_id,
                "input_id": website_info.get("input_id") or website_id,
                "url": website_info.get("url"),
                "webpage_text": website_info.get("html"),
                "domain": website_info.get("domain"),
                "ip": website_info.get("ip"),
                "asn": website_info.get("asn"),
                "bgp_prefix": website_info.get("bgp_prefix"),
                "c_block": website_info.get("c_block"),
                "city": website_info.get("city"),
                "owner_name": website_info.get("owner_name"),
                "owner_tags": website_info.get("owner_tags"),
                "association": "; ".join(path_descriptions),
                "score": candidate["score"],
            }
        )
    return evidence_items


def clean_prompt_record_id(value: object) -> str:
    return str(value or "").strip().strip("'\"`").rstrip(".,;")


def prompt_id_lookup_key(value: object) -> str:
    normalized = clean_prompt_record_id(value)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.casefold()


def add_prompt_id_mapping(
    prompt_id_map: Dict[str, str],
    prompt_id: object,
    website_id: str,
) -> None:
    normalized = prompt_id_lookup_key(prompt_id)
    if normalized:
        prompt_id_map.setdefault(normalized, website_id)


def build_prompt_id_map(
    query_id: str,
    query_info: Dict[str, object],
    evidence_items: Sequence[Dict[str, object]],
) -> Dict[str, str]:
    prompt_id_map: Dict[str, str] = {}
    add_prompt_id_mapping(prompt_id_map, query_id, query_id)
    add_prompt_id_mapping(prompt_id_map, query_info.get("input_id"), query_id)
    add_prompt_id_mapping(prompt_id_map, query_info.get("ip"), query_id)
    add_prompt_id_mapping(prompt_id_map, query_info.get("domain"), query_id)
    add_prompt_id_mapping(prompt_id_map, query_info.get("c_block"), query_id)
    add_prompt_id_mapping(prompt_id_map, query_info.get("city"), query_id)
    add_prompt_id_mapping(prompt_id_map, query_info.get("asn"), query_id)
    add_prompt_id_mapping(prompt_id_map, query_info.get("bgp_prefix"), query_id)
    for query_alias in (
        "query",
        "query asset",
        "query website",
        "target",
        "target website",
        "current website",
        "current record",
        "N/A",
        "n/a",
        "None",
        "none",
        "unknown",
        "xxx",
    ):
        add_prompt_id_mapping(prompt_id_map, query_alias, query_id)

    for item in evidence_items:
        website_id = str(item.get("website_id") or "")
        if not website_id:
            continue
        add_prompt_id_mapping(prompt_id_map, website_id, website_id)
        add_prompt_id_mapping(prompt_id_map, item.get("input_id"), website_id)
        add_prompt_id_mapping(prompt_id_map, item.get("ip"), website_id)
        add_prompt_id_mapping(prompt_id_map, item.get("domain"), website_id)
        add_prompt_id_mapping(prompt_id_map, item.get("c_block"), website_id)
        add_prompt_id_mapping(prompt_id_map, item.get("city"), website_id)
        add_prompt_id_mapping(prompt_id_map, item.get("asn"), website_id)
        add_prompt_id_mapping(prompt_id_map, item.get("bgp_prefix"), website_id)
    return prompt_id_map


def resolve_retrieval_requests(
    retrieval_requests: Sequence[Tuple[str, str]],
    prompt_id_map: Dict[str, str],
    default_website_id: Optional[str] = None,
) -> List[Tuple[str, str, str]]:
    resolved_requests: List[Tuple[str, str, str]] = []
    for requested_id, meta_path in retrieval_requests:
        normalized_id = prompt_id_lookup_key(requested_id)
        resolved_id = prompt_id_map.get(normalized_id)
        if not resolved_id and default_website_id:
            resolved_id = default_website_id
        if resolved_id:
            resolved_requests.append((normalized_id, resolved_id, meta_path))
    return resolved_requests


def normalize_owner_key(text: Optional[str]) -> str:
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKD", normalize_unicode_surface(text)).casefold()
    tokens = [
        "".join(character for character in token if character.isalnum())
        for token in re.split(r"\s+", normalized)
    ]
    return " ".join(token for token in tokens if token)


def compact_owner_key(text: Optional[str]) -> str:
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKD", normalize_unicode_surface(text)).casefold()
    return "".join(character for character in normalized if character.isalnum())


def normalize_unicode_surface(text: Optional[str]) -> str:
    if not text:
        return ""

    normalized = unicodedata.normalize("NFKC", str(text).replace("\xa0", " "))
    characters: List[str] = []
    for character in normalized:
        if unicodedata.category(character).startswith("C"):
            characters.append(" ")
        else:
            characters.append(character)
    return re.sub(r"\s+", " ", "".join(characters)).strip()


def clean_owner_surface(text: Optional[str]) -> str:
    if not text:
        return ""

    cleaned = normalize_unicode_surface(text)
    cleaned = cleaned.replace("@", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"^(?:copyright|©)\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^\d{4}(?:\s*[-/]\s*\d{4})?\s*", "", cleaned)
    cleaned = re.sub(r"\b\d{4}(?:\s*[-/]\s*\d{4})?\b$", "", cleaned).strip()
    cleaned = re.sub(
        r"\b(?:all rights reserved|credits|powered by|built with|home page)\b.*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = cleaned.strip(" \t\r\n|;,:.-")
    return cleaned


def get_query_domain_label(domain: Optional[str]) -> str:
    if not domain:
        return ""

    host = str(domain).strip().lower()
    host = re.sub(r"^[a-z]+://", "", host)
    host = host.split("/", maxsplit=1)[0]
    host = host.split(":", maxsplit=1)[0]
    labels = [label for label in host.split(".") if label]
    if not labels:
        return ""
    return labels[0]


def relaxed_owner_key(text: Optional[str]) -> str:
    tokens = [
        token
        for token in normalize_owner_key(text).split()
        if token and token not in OWNER_RELAXED_STOPWORDS
    ]
    return " ".join(tokens)


def compute_initialism(text: Optional[str]) -> str:
    words = re.findall(r"[A-Za-z]+", text or "")
    return "".join(word[0].upper() for word in words if word)


def is_acronym_like(text: Optional[str]) -> bool:
    compact_text = re.sub(r"[^A-Za-z0-9]+", "", text or "")
    return 2 <= len(compact_text) <= 8 and compact_text.upper() == compact_text


def find_domain_display_name(domain: Optional[str], html_text: Optional[str]) -> Optional[str]:
    compact_domain = compact_owner_key(get_query_domain_label(domain))
    if not compact_domain:
        return None

    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'&.+-]*", html_text or "")
    candidates: List[Tuple[int, str]] = []
    allowed_compact_forms = {
        compact_domain,
        f"{compact_domain}in",
        f"{compact_domain}com",
        f"{compact_domain}couk",
        f"{compact_domain}uk",
        f"{compact_domain}us",
    }
    for index in range(len(words)):
        max_window = min(6, len(words) - index)
        for size in range(1, max_window + 1):
            phrase = " ".join(words[index : index + size]).strip(" .-|")
            compact_phrase = compact_owner_key(phrase)
            if compact_phrase in allowed_compact_forms:
                preference = 0 if compact_phrase != compact_domain else 1
                candidates.append((preference, phrase))

    if not candidates:
        return None

    candidates.sort(key=lambda item: (item[0], len(item[1].split()), len(item[1])))
    return candidates[0][1]


def canonicalize_owner_surface(text: Optional[str]) -> str:
    cleaned = clean_owner_surface(text)
    if not cleaned:
        return ""

    for pattern in OWNER_GENERIC_PREFIX_PATTERNS:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    for pattern in OWNER_GENERIC_SUFFIX_PATTERNS:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)

    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t\r\n|;,:.-")
    return cleaned


def owner_needs_canonicalization(text: Optional[str]) -> bool:
    normalized = normalize_owner_key(text)
    if not normalized:
        return False

    words = normalized.split()
    if len(words) >= 5:
        return True
    if "," in str(text or ""):
        return True
    if any(
        normalized.startswith(prefix)
        for prefix in (
            "why ",
            "find ",
            "all ",
            "photography ",
            "development ",
            "thank ",
        )
    ):
        return True
    if any(
        marker in normalized
        for marker in ("contact", "info", "resources", "florist", "section", "devotedly", "presenting")
    ):
        return True
    return False


def owner_is_supported_by_query_html(owner_name: Optional[str], html_text: Optional[str]) -> bool:
    compact_owner = compact_owner_key(owner_name)
    compact_html = compact_owner_key(html_text)
    if not compact_owner or not compact_html:
        return False
    return compact_owner in compact_html


def surface_matches_domain(name: Optional[str], domain: Optional[str]) -> bool:
    compact_name = compact_owner_key(name)
    compact_domain = compact_owner_key(get_query_domain_label(domain).replace("-", " "))
    if not compact_name or not compact_domain:
        return False
    if compact_name in compact_domain or compact_domain in compact_name:
        min_required_length = max(5, int(len(compact_domain) * 0.6))
        if len(compact_name) < min_required_length:
            return False
        return True
    return SequenceMatcher(None, compact_name, compact_domain).ratio() >= 0.84


def is_plausible_owner_surface(text: Optional[str]) -> bool:
    cleaned = canonicalize_owner_surface(text)
    if not cleaned:
        return False

    normalized = normalize_owner_key(cleaned)
    if not normalized:
        return False

    rejected_phrases = {
        "login",
        "sign in",
        "home",
        "home page",
        "all rights reserved",
        "copyright",
        "none",
        "what",
        "why",
        "all",
        "find",
        "thank you",
    }
    if normalized in rejected_phrases:
        return False
    if len(cleaned) > 100:
        return False
    if len(normalized.split()) > 10:
        return False
    return True


def infer_query_self_owner_candidate(
    query_id: str,
    query_info: Dict[str, object],
) -> Optional[Dict[str, object]]:
    html_text = " ".join(str(query_info.get("html") or "").split())
    domain = query_info.get("domain")
    if not html_text and not domain:
        return None

    best_candidate: Optional[Dict[str, object]] = None

    for signal, score, pattern in QUERY_SELF_IDENTITY_PATTERNS:
        match = pattern.search(html_text)
        if not match:
            continue

        owner_name = canonicalize_owner_surface(match.group("name"))
        if not is_plausible_owner_surface(owner_name):
            continue

        candidate = {
            "owner_name": owner_name,
            "score": score,
            "website_ids": (query_id,),
            "support_count": 1,
            "associations": (signal,),
            "owner_tags": (),
        }
        if best_candidate is None or float(candidate["score"]) > float(best_candidate["score"]):
            best_candidate = candidate

    for segment in re.split(r"[|]", html_text):
        fallback_name = canonicalize_owner_surface(segment)
        if not is_plausible_owner_surface(fallback_name):
            continue
        if not surface_matches_domain(fallback_name, domain):
            continue
        if len(normalize_owner_key(fallback_name).split()) > 4:
            continue

        fallback_candidate = {
            "owner_name": fallback_name,
            "score": 2.75,
            "website_ids": (query_id,),
            "support_count": 1,
            "associations": ("query webpage/domain name match",),
            "owner_tags": (),
        }
        if best_candidate is None or float(fallback_candidate["score"]) > float(best_candidate["score"]):
            best_candidate = fallback_candidate

    domain_display_name = canonicalize_owner_surface(find_domain_display_name(domain, html_text))
    if is_plausible_owner_surface(domain_display_name):
        domain_display_candidate = {
            "owner_name": domain_display_name,
            "score": 2.9,
            "website_ids": (query_id,),
            "support_count": 1,
            "associations": ("query webpage/domain display match",),
            "owner_tags": (),
        }
        if best_candidate is None or owner_needs_canonicalization(best_candidate["owner_name"]):
            best_candidate = domain_display_candidate

    return best_candidate


def merge_query_self_owner_candidate(
    owner_candidates: Sequence[Dict[str, object]],
    query_id: str,
    query_info: Dict[str, object],
) -> Tuple[List[Dict[str, object]], Optional[Dict[str, object]]]:
    query_self_candidate = infer_query_self_owner_candidate(query_id, query_info)
    if query_self_candidate is None:
        return list(owner_candidates), None

    merged_candidates = [dict(candidate) for candidate in owner_candidates]
    target_key = compact_owner_key(query_self_candidate["owner_name"])
    merged = False

    for candidate in merged_candidates:
        if compact_owner_key(candidate["owner_name"]) != target_key:
            continue

        candidate["score"] = float(candidate.get("score", 0.0)) + float(query_self_candidate["score"])
        candidate["website_ids"] = tuple(
            dict.fromkeys(tuple(candidate.get("website_ids", ())) + query_self_candidate["website_ids"])
        )
        candidate["support_count"] = len(set(candidate["website_ids"]))
        candidate["associations"] = tuple(
            dict.fromkeys(tuple(candidate.get("associations", ())) + query_self_candidate["associations"])
        )
        candidate["owner_tags"] = tuple(candidate.get("owner_tags", ()))
        merged = True
        break

    if not merged:
        merged_candidates.append(query_self_candidate)

    merged_candidates.sort(
        key=lambda item: (-float(item["score"]), -int(item["support_count"]), item["owner_name"])
    )
    return merged_candidates, query_self_candidate


def aggregate_owner_candidates(
    evidence_items: Sequence[Dict[str, object]],
) -> List[Dict[str, object]]:
    grouped: Dict[str, Dict[str, object]] = {}

    for item in evidence_items:
        owner_name = item.get("owner_name")
        if not owner_name:
            continue

        entry = grouped.setdefault(
            owner_name,
            {
                "owner_name": owner_name,
                "score": 0.0,
                "website_ids": [],
                "associations": [],
                "tag_counter": Counter(),
            },
        )
        entry["score"] += float(item.get("score", 0.0))
        entry["website_ids"].append(item["website_id"])

        known_associations = set(entry["associations"])
        for association in str(item.get("association") or "").split(";"):
            normalized_association = association.strip()
            if normalized_association and normalized_association not in known_associations:
                entry["associations"].append(normalized_association)
                known_associations.add(normalized_association)

        for tag in item.get("owner_tags") or ():
            entry["tag_counter"][tag] += 1

    owner_candidates = []
    for entry in grouped.values():
        tag_counter = entry["tag_counter"]
        owner_candidates.append(
            {
                "owner_name": entry["owner_name"],
                "score": entry["score"],
                "website_ids": tuple(dict.fromkeys(entry["website_ids"])),
                "support_count": len(set(entry["website_ids"])),
                "associations": tuple(entry["associations"]),
                "owner_tags": tuple(tag for tag, _ in tag_counter.most_common()),
            }
        )

    owner_candidates.sort(
        key=lambda item: (-item["score"], -item["support_count"], item["owner_name"])
    )
    return owner_candidates


def build_owner_candidate_summary(owner_candidates: Sequence[Dict[str, object]]) -> str:
    if not owner_candidates:
        return "None"

    lines = []
    for index, candidate in enumerate(owner_candidates, start=1):
        websites = ", ".join(candidate["website_ids"]) or "None"
        associations = "; ".join(candidate["associations"]) or "None"
        tags = ", ".join(candidate["owner_tags"]) or "None"
        lines.append(
            "Candidate {index}: owner [{owner_name}], supporting websites: [{websites}], "
            "support count: {support_count}, aggregated evidence score: {score:.3f}, "
            "supporting associations: {associations}, suggested tags: [{tags}]".format(
                index=index,
                owner_name=candidate["owner_name"],
                websites=websites,
                support_count=candidate["support_count"],
                score=float(candidate["score"]),
                associations=associations,
                tags=tags,
            )
        )
    return "\n".join(lines)


def summarize_owner_candidates_for_trace(
    owner_candidates: Sequence[Dict[str, object]],
    limit: int = 3,
) -> List[Dict[str, object]]:
    summarized: List[Dict[str, object]] = []
    for candidate in owner_candidates[:limit]:
        summarized.append(
            {
                "owner_name": candidate.get("owner_name"),
                "score": round(float(candidate.get("score", 0.0)), 3),
                "support_count": int(candidate.get("support_count", 0)),
                "associations": list(candidate.get("associations", ()) or ()),
            }
        )
    return summarized


def extract_final_owner_name(result_text: str) -> Optional[str]:
    if not result_text:
        return None
    match = FINAL_OWNER_PATTERN.search(result_text)
    if not match:
        return None
    owner_name = match.group("owner").strip()
    return owner_name or None


def extract_final_tags(result_text: str) -> Optional[str]:
    if not result_text:
        return None
    match = OWNER_TAGS_PATTERN.search(result_text)
    if not match:
        return None
    tags = match.group("tags").strip()
    return tags or None


def replace_final_owner_name(result_text: str, owner_name: str) -> str:
    if not result_text:
        return result_text
    match = FINAL_OWNER_PATTERN.search(result_text)
    if not match:
        return result_text
    owner_start, owner_end = match.span("owner")
    return f"{result_text[:owner_start]}{owner_name}{result_text[owner_end:]}"


def canonicalize_predicted_owner_name(
    owner_name: Optional[str],
    query_info: Dict[str, object],
    query_self_candidate: Optional[Dict[str, object]],
) -> Optional[str]:
    canonical_owner = canonicalize_owner_surface(owner_name)
    if not canonical_owner:
        return canonical_owner

    html_text = str(query_info.get("html") or "")
    query_self_name = (
        canonicalize_owner_surface(query_self_candidate["owner_name"])
        if query_self_candidate
        else ""
    )
    domain_display_name = canonicalize_owner_surface(
        find_domain_display_name(query_info.get("domain"), html_text)
    )
    if query_self_name and owner_needs_canonicalization(query_self_name) and domain_display_name:
        query_self_name = domain_display_name

    owner_supported = owner_is_supported_by_query_html(canonical_owner, html_text)
    query_self_supported = owner_is_supported_by_query_html(query_self_name, html_text)

    if is_acronym_like(canonical_owner) and query_self_name:
        compact_owner = re.sub(r"[^A-Za-z0-9]+", "", canonical_owner.upper())
        if (
            compute_initialism(query_self_name) == compact_owner
            or query_self_supported
        ):
            return query_self_name

    if owner_needs_canonicalization(canonical_owner):
        for candidate_name in (domain_display_name, query_self_name):
            if candidate_name and not owner_needs_canonicalization(candidate_name):
                return candidate_name
        return canonical_owner

    if query_self_name:
        relaxed_owner = relaxed_owner_key(canonical_owner)
        relaxed_query_self = relaxed_owner_key(query_self_name)

        if "," in canonical_owner and query_self_supported:
            return query_self_name

        if relaxed_owner and relaxed_owner == relaxed_query_self:
            if OWNER_COMPANY_SUFFIX_PATTERN.search(canonical_owner) and len(query_self_name) <= len(canonical_owner):
                return query_self_name

        if (
            relaxed_owner
            and relaxed_query_self
            and relaxed_owner in relaxed_query_self
            and 0 < len(relaxed_query_self.split()) - len(relaxed_owner.split()) <= 2
            and query_self_supported
        ):
            return query_self_name

        if not owner_supported and query_self_supported and not owner_needs_canonicalization(query_self_name):
            return query_self_name

    if (
        domain_display_name
        and not owner_supported
        and owner_is_supported_by_query_html(domain_display_name, html_text)
        and not owner_needs_canonicalization(domain_display_name)
    ):
        return domain_display_name

    return canonical_owner


def align_predicted_owner_to_candidates(
    owner_name: Optional[str],
    owner_candidates: Sequence[Dict[str, object]],
) -> Optional[str]:
    if not owner_name or not owner_candidates:
        return owner_name

    candidate_names = [
        canonicalize_owner_surface(candidate.get("owner_name"))
        for candidate in owner_candidates
        if candidate.get("owner_name")
    ]
    candidate_names = [candidate_name for candidate_name in candidate_names if candidate_name]
    if not candidate_names:
        return owner_name

    owner_compact = compact_owner_key(owner_name)
    owner_relaxed = relaxed_owner_key(owner_name)
    if not owner_compact and not owner_relaxed:
        return owner_name

    for candidate_name in candidate_names:
        if (
            owner_compact
            and owner_compact == compact_owner_key(candidate_name)
        ) or (
            owner_relaxed
            and owner_relaxed == relaxed_owner_key(candidate_name)
        ):
            return candidate_name

    if len(candidate_names) != 1:
        return owner_name

    sole_candidate = candidate_names[0]
    sole_compact = compact_owner_key(sole_candidate)
    sole_relaxed = relaxed_owner_key(sole_candidate)
    similarity = SequenceMatcher(None, owner_compact, sole_compact).ratio() if owner_compact and sole_compact else 0.0
    if (
        similarity >= 0.82
        or (owner_relaxed and sole_relaxed and owner_relaxed in sole_relaxed)
        or (owner_compact and sole_compact and owner_compact in sole_compact)
        or (owner_compact and sole_compact and sole_compact in owner_compact)
    ):
        return sole_candidate
    return owner_name


def apply_owner_name_canonicalization(
    final_result: str,
    query_info: Dict[str, object],
    query_self_candidate: Optional[Dict[str, object]],
    owner_candidates: Sequence[Dict[str, object]],
) -> str:
    parsed_owner = extract_final_owner_name(final_result)
    if not parsed_owner or parsed_owner.lower() == "none":
        return final_result

    canonical_owner = canonicalize_predicted_owner_name(
        owner_name=parsed_owner,
        query_info=query_info,
        query_self_candidate=query_self_candidate,
    )
    canonical_owner = align_predicted_owner_to_candidates(canonical_owner, owner_candidates)
    if not canonical_owner or compact_owner_key(canonical_owner) == compact_owner_key(parsed_owner):
        return final_result
    return replace_final_owner_name(final_result, canonical_owner)


def is_ip_focused_query_info(query_info: Dict[str, object]) -> bool:
    ip = str(query_info.get("ip") or "").strip()
    if not ip:
        return False

    html_text = str(query_info.get("html") or "")
    if should_use_html_similarity(html_text):
        return False

    query_id = str(query_info.get("id") or "").strip()
    locator = str(query_info.get("url") or "").strip()
    return query_id == ip or locator == ip or not locator


def select_bootstrap_meta_paths(query_info: Dict[str, object]) -> Tuple[str, ...]:
    meta_paths: List[str] = []

    if is_ip_focused_query_info(query_info):
        if query_info.get("c_block"):
            meta_paths.append("m3")
        if query_info.get("bgp_prefix"):
            meta_paths.append("m5")
        if query_info.get("domain"):
            meta_paths.append("m1")
        if query_info.get("asn"):
            meta_paths.append("m6")
        if query_info.get("city"):
            meta_paths.append("m4")
        if should_use_html_similarity(query_info.get("html")):
            meta_paths.append("m2")
    else:
        if query_info.get("domain"):
            meta_paths.append("m1")
        if should_use_html_similarity(query_info.get("html")):
            meta_paths.append("m2")
        if query_info.get("c_block"):
            meta_paths.append("m3")
        if query_info.get("bgp_prefix"):
            meta_paths.append("m5")
        if query_info.get("asn"):
            meta_paths.append("m6")
        if query_info.get("city"):
            meta_paths.append("m4")

    return tuple(dict.fromkeys(meta_paths))


def refresh_retrieval_state(
    kg: MetaRAGGraph,
    memory_paths,
    max_related_websites: int,
    include_raw_ip_evidence: bool = True,
) -> Dict[str, object]:
    top_k_candidates = get_top_k_websites(memory_paths, max_related_websites)
    evidence_items = build_evidence_items(kg, top_k_candidates)
    owner_candidates = aggregate_owner_candidates(evidence_items)
    related_websites_context = MetaRAG_LLM.build_related_websites_context(
        evidence_items,
        include_raw_ip=include_raw_ip_evidence,
    )
    current_top_k_ids = tuple(item["website_id"] for item in evidence_items)
    return {
        "evidence_items": evidence_items,
        "owner_candidates": owner_candidates,
        "related_websites_context": related_websites_context,
        "current_top_k_ids": current_top_k_ids,
    }


def extend_query_retrieval_paths(
    kg: MetaRAGGraph,
    query_id: str,
    memory_paths,
    meta_paths: Sequence[str],
):
    step_paths = []
    for meta_path in meta_paths:
        step_paths.extend(kg.retrieve_paths(query_id, meta_path))

    if not step_paths:
        return memory_paths, step_paths
    return (
        merge_paths_from_step(
            query_id=query_id,
            memory_paths=memory_paths,
            current_paths=step_paths,
        ),
        step_paths,
    )


def has_same_domain_support(candidate: Dict[str, object]) -> bool:
    return any(
        str(association).lower().startswith("same primary domain:")
        for association in candidate.get("associations", ())
    )


def has_direct_identity_support(candidate: Dict[str, object]) -> bool:
    return any(
        str(association).lower().startswith(DIRECT_IDENTITY_ASSOCIATION_PREFIXES)
        for association in candidate.get("associations", ())
    )


def has_only_weak_infrastructure_candidates(
    owner_candidates: Sequence[Dict[str, object]],
) -> bool:
    if not owner_candidates:
        return True

    for candidate in owner_candidates:
        if has_direct_identity_support(candidate):
            return False
        associations = tuple(candidate.get("associations", ()))
        if not associations:
            return False
        if any(
            not str(association).lower().startswith(WEAK_INFRASTRUCTURE_ASSOCIATION_PREFIXES)
            for association in associations
        ):
            return False
    return True


def select_consensus_owner_candidate(
    owner_candidates: Sequence[Dict[str, object]],
) -> Optional[Dict[str, object]]:
    if not owner_candidates:
        return None

    top_candidate = owner_candidates[0]
    if len(owner_candidates) == 1:
        return top_candidate

    second_candidate = owner_candidates[1]
    top_score = float(top_candidate.get("score", 0.0))
    second_score = float(second_candidate.get("score", 0.0))
    score_gap = top_score - second_score
    score_ratio = (top_score / second_score) if second_score > 0 else None

    if has_same_domain_support(top_candidate):
        if score_gap >= 0.75:
            return top_candidate
        if score_ratio is not None and score_ratio >= 1.25:
            return top_candidate
        if (
            top_candidate.get("support_count", 0) > second_candidate.get("support_count", 0)
            and score_gap >= 0.25
        ):
            return top_candidate

    if (
        top_candidate.get("support_count", 0) >= 2
        and top_candidate.get("support_count", 0) > second_candidate.get("support_count", 0)
        and score_gap >= 0.5
    ):
        return top_candidate

    return None


def select_early_stop_owner_candidate(
    owner_candidates: Sequence[Dict[str, object]],
) -> Tuple[Optional[Dict[str, object]], Optional[str]]:
    candidate = select_consensus_owner_candidate(owner_candidates)
    if candidate is None:
        return None, None

    if len(owner_candidates) == 1:
        if has_same_domain_support(candidate):
            return candidate, "single_owner_candidate_same_domain"
        if not has_only_weak_infrastructure_candidates(owner_candidates):
            return candidate, "single_owner_candidate_strong_evidence"
        return None, None

    if has_only_weak_infrastructure_candidates(owner_candidates):
        return None, None

    if has_same_domain_support(candidate):
        return candidate, "consensus_owner_same_domain"

    if int(candidate.get("support_count", 0)) >= 2:
        return candidate, "consensus_owner_multi_support"

    return None, None


def should_apply_heuristic_early_stop(retrieval_termination_policy: str) -> bool:
    return retrieval_termination_policy == "heuristic"


def should_use_bootstrap_retrieval(retrieval_termination_policy: str) -> bool:
    return retrieval_termination_policy != "llm"


def should_use_local_answer_overrides(retrieval_termination_policy: str) -> bool:
    return retrieval_termination_policy != "llm"


def has_top_k_converged(
    previous_top_k_ids: Sequence[str],
    current_top_k_ids: Sequence[str],
) -> bool:
    return bool(previous_top_k_ids) and tuple(previous_top_k_ids) == tuple(current_top_k_ids)


def append_empty_retrieval_feedback(
    related_websites_context: str,
    empty_retrieval_failures: Sequence[Dict[str, object]],
) -> str:
    if not empty_retrieval_failures:
        return related_websites_context

    lines = []
    for failure in empty_retrieval_failures:
        request_texts = []
        for request in failure.get("requests", []) or []:
            if not isinstance(request, dict):
                continue
            requested_id = request.get("requested_id") or request.get("resolved_website_id")
            path_label = request.get("path_label") or request.get("meta_path")
            if requested_id and path_label:
                request_texts.append(f"ID {requested_id}, Path {path_label}")
        if request_texts:
            lines.append(
                f"Round {failure.get('round_index')}: retrieval returned zero records for "
                + "; ".join(request_texts)
                + ". Avoid repeating a zero-result path unless there is a new reason."
            )
    if not lines:
        return related_websites_context

    base_context = related_websites_context if related_websites_context else "None"
    return (
        f"{base_context}\n\n"
        "[Previous zero-result retrievals: "
        + " ".join(lines)
        + "]"
    )


def apply_owner_consensus_fallback(
    final_result: str,
    owner_candidates: Sequence[Dict[str, object]],
) -> str:
    parsed_owner = extract_final_owner_name(final_result)
    if parsed_owner and parsed_owner.lower() != "none":
        return final_result

    candidate = select_consensus_owner_candidate(owner_candidates)
    if candidate is None:
        return final_result
    tags = ", ".join(candidate["owner_tags"]) if candidate["owner_tags"] else "None"
    support_websites = ", ".join(candidate["website_ids"]) or "None"
    associations = "; ".join(candidate["associations"]) or "None"
    return (
        f"Owner Name: {candidate['owner_name']}; Tags: {tags}; Reason: "
        "The retrieved evidence consistently supports a single owner candidate. "
        f"Related website(s) {support_websites} explicitly identify this owner, "
        f"and no competing owner appears in the retrieved evidence. "
        f"Supporting associations: {associations}."
    )


def build_unresolved_final_result(reason: str) -> str:
    normalized_reason = " ".join(str(reason or "").split()).strip()
    if not normalized_reason:
        normalized_reason = "No sufficiently reliable final answer was produced."
    return f"Owner Name: None; Tags: None; Reason: {normalized_reason}"


def apply_query_self_identity_fallback(
    final_result: str,
    owner_candidates: Sequence[Dict[str, object]],
    query_self_candidate: Optional[Dict[str, object]],
) -> str:
    if query_self_candidate is None:
        return final_result

    parsed_owner = extract_final_owner_name(final_result)
    normalized_result_owner = normalize_owner_key(parsed_owner)
    normalized_self_owner = normalize_owner_key(query_self_candidate["owner_name"])
    normalized_candidate_map = {
        normalize_owner_key(candidate["owner_name"]): candidate for candidate in owner_candidates
    }
    matching_candidate = normalized_candidate_map.get(normalized_self_owner)

    if normalized_result_owner and normalized_result_owner == normalized_self_owner:
        return final_result

    if normalized_result_owner and normalized_result_owner not in {"none", ""}:
        if normalized_result_owner in normalized_candidate_map:
            return final_result
        if matching_candidate is not None:
            tags = ", ".join(matching_candidate["owner_tags"]) if matching_candidate["owner_tags"] else "None"
            support_websites = ", ".join(matching_candidate["website_ids"]) or "None"
            associations = "; ".join(matching_candidate["associations"]) or "None"
            return (
                f"Owner Name: {matching_candidate['owner_name']}; Tags: {tags}; Reason: "
                "The query webpage directly self-identifies this name, and it also appears in the "
                "retrieved owner candidate summary. This direct query-page evidence is more consistent "
                f"with the retrieved candidates than the previous answer. Supporting websites: {support_websites}. "
                f"Supporting associations: {associations}."
            )
        return final_result

    if matching_candidate is not None:
        tags = ", ".join(matching_candidate["owner_tags"]) if matching_candidate["owner_tags"] else "None"
        support_websites = ", ".join(matching_candidate["website_ids"]) or "None"
        associations = "; ".join(matching_candidate["associations"]) or "None"
        return (
            f"Owner Name: {matching_candidate['owner_name']}; Tags: {tags}; Reason: "
            "The query webpage directly self-identifies this name, and the same name also appears in "
            f"the retrieved owner candidates. Supporting websites: {support_websites}. "
            f"Supporting associations: {associations}."
        )

    if has_only_weak_infrastructure_candidates(owner_candidates):
        associations = "; ".join(query_self_candidate["associations"]) or "None"
        return (
            f"Owner Name: {query_self_candidate['owner_name']}; Tags: None; Reason: "
            "The retrieved owner candidates are absent or only weakly supported by infrastructure-level "
            "signals such as shared IP/C-block or city. The query webpage itself directly self-identifies "
            f"this name, so it is the strongest available website identity signal. Supporting associations: {associations}."
        )

    return final_result


class MetaRAGEngine:
    def __init__(
        self,
        kg: MetaRAGGraph,
        llm: MetaRAG_LLM,
        max_related_websites: int = MAX_RELATED_WEBSITES,
        max_reasoning_steps: int = MAX_REASONING_STEPS,
        disabled_meta_paths: Sequence[str] = (),
        retrieval_termination_policy: str = RETRIEVAL_TERMINATION_POLICIES[0],
        query_context_mode: str = QUERY_CONTEXT_MODES[0],
        continue_on_empty_retrieval: bool = False,
    ) -> None:
        if retrieval_termination_policy not in RETRIEVAL_TERMINATION_POLICIES:
            raise ValueError(
                "Unknown retrieval termination policy: "
                f"{retrieval_termination_policy!r}. Expected one of "
                f"{RETRIEVAL_TERMINATION_POLICIES}."
            )
        if query_context_mode not in QUERY_CONTEXT_MODES:
            raise ValueError(
                "Unknown query context mode: "
                f"{query_context_mode!r}. Expected one of {QUERY_CONTEXT_MODES}."
            )
        self.kg = kg
        self.llm = llm
        self.max_related_websites = max_related_websites
        self.max_reasoning_steps = max_reasoning_steps
        self.retrieval_termination_policy = retrieval_termination_policy
        self.query_context_mode = query_context_mode
        self.continue_on_empty_retrieval = continue_on_empty_retrieval
        self.disabled_meta_paths = tuple(
            meta_path for meta_path in META_PATH_ORDER if meta_path in set(disabled_meta_paths)
        )
        self.enabled_meta_paths = tuple(
            meta_path for meta_path in META_PATH_ORDER if meta_path not in set(self.disabled_meta_paths)
        )
        self.enabled_prompt_path_labels = tuple(
            META_PATH_PROMPT_LABELS[meta_path]
            for meta_path in META_PATH_PROMPT_ORDER
            if meta_path in self.enabled_meta_paths
            if meta_path in META_PATH_PROMPT_LABELS
        )

    def identify(self, query_website_id: str) -> Dict[str, object]:
        query_info = self.kg.get_website_info(query_website_id)
        if not query_info:
            raise ValueError(f"Unknown query website: {query_website_id}")

        started_at = time.perf_counter()
        llm_metrics_cursor = self.llm.get_metrics_cursor()
        memory_paths = []
        previous_top_k_ids: Tuple[str, ...] = ()
        related_websites_context = "None"
        evidence_items: List[Dict[str, object]] = []
        owner_candidates: List[Dict[str, object]] = []
        requested_meta_path_counts: Counter = Counter()
        retrieved_path_counts_by_meta_path: Counter = Counter()
        dynamic_stop_reason: Optional[str] = None
        empty_retrieval_failures: List[Dict[str, object]] = []
        skip_dynamic_retrieval = False
        early_stop_candidate: Optional[Dict[str, object]] = None
        dynamic_round_traces: List[Dict[str, object]] = []

        if should_use_bootstrap_retrieval(self.retrieval_termination_policy):
            bootstrap_meta_paths = filter_meta_paths(
                select_bootstrap_meta_paths(query_info),
                self.disabled_meta_paths,
            )
        else:
            bootstrap_meta_paths = ()
        reasoning_metrics: Dict[str, object] = {
            "query_input_id": query_info.get("input_id") or query_info.get("id"),
            "bootstrap_meta_paths": list(bootstrap_meta_paths),
            "bootstrap_retrieval_rounds": 0,
            "dynamic_decision_rounds": 0,
            "dynamic_retrieval_rounds": 0,
            "dynamic_retrieval_request_count": 0,
            "id_resolution_fallback_count": 0,
            "requested_meta_path_counts": {},
            "retrieved_path_counts_by_meta_path": {},
            "retrieved_path_count": 0,
            "owner_candidate_count": 0,
            "query_self_candidate_found": False,
            "query_self_candidate_name": None,
            "consensus_fallback_applied": False,
            "query_self_identity_fallback_applied": False,
            "owner_canonicalization_applied": False,
            "reasoning_mode": "llm_direct",
            "dynamic_stop_reason": None,
            "retrieval_termination_policy": self.retrieval_termination_policy,
            "query_context_mode": self.query_context_mode,
            "continue_on_empty_retrieval": self.continue_on_empty_retrieval,
            "empty_retrieval_failure_count": 0,
            "empty_retrieval_failures": [],
            "dynamic_round_traces": [],
        }

        for meta_path in bootstrap_meta_paths:
            reasoning_metrics["bootstrap_retrieval_rounds"] += 1
            requested_meta_path_counts[meta_path] += 1
            memory_paths, step_paths = extend_query_retrieval_paths(
                kg=self.kg,
                query_id=query_website_id,
                memory_paths=memory_paths,
                meta_paths=(meta_path,),
            )
            increment_meta_path_counter(retrieved_path_counts_by_meta_path, step_paths)
            retrieval_state = refresh_retrieval_state(
                kg=self.kg,
                memory_paths=memory_paths,
                max_related_websites=self.max_related_websites,
                include_raw_ip_evidence=self.query_context_mode != "paper-ip-key",
            )
            evidence_items = retrieval_state["evidence_items"]
            owner_candidates = retrieval_state["owner_candidates"]
            related_websites_context = retrieval_state["related_websites_context"]
            previous_top_k_ids = retrieval_state["current_top_k_ids"]
            if owner_candidates and should_apply_heuristic_early_stop(
                self.retrieval_termination_policy
            ):
                consensus_candidate, early_stop_reason = select_early_stop_owner_candidate(
                    owner_candidates
                )
                if consensus_candidate is not None:
                    early_stop_candidate = dict(consensus_candidate)
                    dynamic_stop_reason = early_stop_reason or "bootstrap_owner_candidates_found"
                    skip_dynamic_retrieval = True
                    print_console_safe(
                        f"[Query {query_website_id}][Early Stop] reason={dynamic_stop_reason} "
                        f"owner={consensus_candidate['owner_name']}"
                    )
                    break

        dynamic_round_index = 0
        for _ in range(self.max_reasoning_steps):
            if skip_dynamic_retrieval:
                break
            dynamic_round_index += 1
            print_console_safe(
                f"[Query {query_website_id}][Round {dynamic_round_index}] dynamic_retrieval"
            )
            round_trace: Dict[str, object] = {
                "round_index": dynamic_round_index,
                "top_k_before": list(previous_top_k_ids),
                "owner_candidates_before": summarize_owner_candidates_for_trace(owner_candidates),
            }
            prompt_id_map = build_prompt_id_map(
                query_id=query_website_id,
                query_info=query_info,
                evidence_items=evidence_items,
            )
            round_trace["available_prompt_ids"] = dict(sorted(prompt_id_map.items()))
            prompt = self.llm.build_dynamic_retrieval_prompt(
                target_info=query_info,
                related_websites_info=append_empty_retrieval_feedback(
                    related_websites_context,
                    empty_retrieval_failures,
                ),
                allowed_path_labels=self.enabled_prompt_path_labels,
                query_context_mode=self.query_context_mode,
            )
            reasoning_metrics["dynamic_decision_rounds"] += 1
            response = self.llm.generate(prompt, purpose="dynamic_retrieval")
            normalized_response = str(response).strip()
            round_trace["llm_response"] = normalized_response

            if normalized_response.lower() == "yes":
                round_trace["decision"] = "sufficient"
                dynamic_stop_reason = "llm_sufficient"
                dynamic_round_traces.append(round_trace)
                break

            retrieval_requests = parse_llm_retrieval_requests(
                normalized_response,
                allowed_meta_paths=self.enabled_meta_paths,
            )
            if not retrieval_requests and normalized_response.lower().startswith("no"):
                retrieval_requests = [
                    (str(query_info.get("input_id") or query_website_id), meta_path)
                    for meta_path in extract_path_mentions(
                        normalized_response,
                        allowed_meta_paths=self.enabled_meta_paths,
                    )
                ]
            round_trace["parsed_requests"] = [
                {
                    "website_id": request_website_id,
                    "meta_path": meta_path,
                    "path_label": META_PATH_PROMPT_LABELS.get(meta_path, meta_path),
                }
                for request_website_id, meta_path in retrieval_requests
            ]
            id_resolution_fallbacks = [
                {
                    "requested_id": clean_prompt_record_id(request_website_id),
                    "normalized_id": prompt_id_lookup_key(request_website_id),
                    "resolved_website_id": query_website_id,
                    "meta_path": meta_path,
                    "path_label": META_PATH_PROMPT_LABELS.get(meta_path, meta_path),
                }
                for request_website_id, meta_path in retrieval_requests
                if prompt_id_lookup_key(request_website_id)
                and prompt_id_lookup_key(request_website_id) not in prompt_id_map
            ]
            if id_resolution_fallbacks:
                round_trace["id_resolution_fallbacks"] = id_resolution_fallbacks
                reasoning_metrics["id_resolution_fallback_count"] += len(
                    id_resolution_fallbacks
                )
            resolved_retrieval_requests = resolve_retrieval_requests(
                retrieval_requests,
                prompt_id_map,
                default_website_id=query_website_id,
            )
            round_trace["resolved_requests"] = [
                {
                    "requested_id": requested_id,
                    "resolved_website_id": resolved_website_id,
                    "meta_path": meta_path,
                    "path_label": META_PATH_PROMPT_LABELS.get(meta_path, meta_path),
                }
                for requested_id, resolved_website_id, meta_path in resolved_retrieval_requests
            ]
            if not retrieval_requests or not resolved_retrieval_requests:
                round_trace["decision"] = "no_valid_retrieval_request"
                dynamic_stop_reason = "no_valid_retrieval_request"
                dynamic_round_traces.append(round_trace)
                break

            reasoning_metrics["dynamic_retrieval_rounds"] += 1
            reasoning_metrics["dynamic_retrieval_request_count"] += len(resolved_retrieval_requests)
            step_paths = []
            for _, request_website_id, meta_path in resolved_retrieval_requests:
                requested_meta_path_counts[meta_path] += 1
                current_step_paths = self.kg.retrieve_paths(request_website_id, meta_path)
                increment_meta_path_counter(retrieved_path_counts_by_meta_path, current_step_paths)
                step_paths.extend(current_step_paths)
            round_trace["retrieved_step_path_count"] = len(step_paths)

            if not step_paths:
                empty_retrieval_failures.append(
                    {
                        "round_index": dynamic_round_index,
                        "requests": [
                            {
                                "requested_id": requested_id,
                                "resolved_website_id": request_website_id,
                                "meta_path": meta_path,
                                "path_label": META_PATH_PROMPT_LABELS.get(meta_path, meta_path),
                            }
                            for requested_id, request_website_id, meta_path in resolved_retrieval_requests
                        ],
                    }
                )
                if self.continue_on_empty_retrieval:
                    round_trace["decision"] = "empty_retrieval_continue"
                    dynamic_round_traces.append(round_trace)
                    continue
                round_trace["decision"] = "retrieval_returned_no_paths"
                dynamic_stop_reason = "retrieval_returned_no_paths"
                dynamic_round_traces.append(round_trace)
                break

            memory_paths = merge_paths_from_step(
                query_id=query_website_id,
                memory_paths=memory_paths,
                current_paths=step_paths,
            )

            retrieval_state = refresh_retrieval_state(
                kg=self.kg,
                memory_paths=memory_paths,
                max_related_websites=self.max_related_websites,
                include_raw_ip_evidence=self.query_context_mode != "paper-ip-key",
            )
            evidence_items = retrieval_state["evidence_items"]
            owner_candidates = retrieval_state["owner_candidates"]
            current_top_k_ids = retrieval_state["current_top_k_ids"]
            related_websites_context = retrieval_state["related_websites_context"]
            round_trace["top_k_after"] = list(current_top_k_ids)
            round_trace["owner_candidates_after"] = summarize_owner_candidates_for_trace(
                owner_candidates
            )

            if (
                self.retrieval_termination_policy == "paper"
                and has_top_k_converged(previous_top_k_ids, current_top_k_ids)
            ):
                round_trace["decision"] = "top_k_converged"
                dynamic_stop_reason = "top_k_converged"
                dynamic_round_traces.append(round_trace)
                break

            if should_apply_heuristic_early_stop(self.retrieval_termination_policy):
                consensus_candidate, early_stop_reason = select_early_stop_owner_candidate(
                    owner_candidates
                )
                if consensus_candidate is not None:
                    round_trace["decision"] = "heuristic_early_stop"
                    round_trace["early_stop_reason"] = early_stop_reason
                    dynamic_round_traces.append(round_trace)
                    early_stop_candidate = dict(consensus_candidate)
                    dynamic_stop_reason = early_stop_reason or "owner_consensus_established"
                    print_console_safe(
                        f"[Query {query_website_id}][Early Stop] reason={dynamic_stop_reason} "
                        f"owner={consensus_candidate['owner_name']}"
                    )
                    break

            round_trace["decision"] = "continue"
            dynamic_round_traces.append(round_trace)
            previous_top_k_ids = current_top_k_ids

        if dynamic_stop_reason is None:
            if skip_dynamic_retrieval:
                dynamic_stop_reason = "bootstrap_consensus_established"
            elif dynamic_round_index >= self.max_reasoning_steps:
                dynamic_stop_reason = "max_reasoning_steps_reached"
            elif owner_candidates:
                dynamic_stop_reason = "bootstrap_paths_exhausted"
            else:
                dynamic_stop_reason = "no_owner_candidates"

        if should_use_local_answer_overrides(self.retrieval_termination_policy):
            owner_candidates, query_self_candidate = merge_query_self_owner_candidate(
                owner_candidates=owner_candidates,
                query_id=query_website_id,
                query_info=query_info,
            )
        else:
            query_self_candidate = None
        reasoning_metrics["query_self_candidate_found"] = query_self_candidate is not None
        reasoning_metrics["query_self_candidate_name"] = (
            query_self_candidate.get("owner_name") if query_self_candidate else None
        )
        owner_candidate_summary = build_owner_candidate_summary(owner_candidates)
        if early_stop_candidate is not None:
            matched_candidate = next(
                (
                    candidate
                    for candidate in owner_candidates
                    if compact_owner_key(candidate["owner_name"])
                    == compact_owner_key(early_stop_candidate["owner_name"])
                ),
                None,
            )
            if matched_candidate is not None:
                early_stop_candidate = matched_candidate

        final_prompt = self.llm.build_identification_prompt(
            query_info=query_info,
            related_websites_info=related_websites_context,
            owner_candidate_summary=owner_candidate_summary,
            query_context_mode=self.query_context_mode,
        )
        can_skip_final_identification = (
            early_stop_candidate is not None
            and dynamic_stop_reason
            in {
                "single_owner_candidate_same_domain",
                "single_owner_candidate_strong_evidence",
                "consensus_owner_same_domain",
                "consensus_owner_multi_support",
                "bootstrap_owner_candidates_found",
                "owner_consensus_established",
            }
        )
        if can_skip_final_identification:
            print_console_safe(
                f"[Query {query_website_id}][Final] local_consensus "
                f"owner={early_stop_candidate['owner_name']}"
            )
            final_result = build_unresolved_final_result(
                "A high-confidence owner consensus was already established from the "
                "retrieved evidence, so the final LLM identification step was skipped."
            )
        else:
            print_console_safe(f"[Query {query_website_id}][Final] final_identification")
            try:
                final_result = self.llm.generate(final_prompt, purpose="final_identification")
            except Exception as exc:
                fallback_candidate = early_stop_candidate or select_consensus_owner_candidate(
                    owner_candidates
                )
                if fallback_candidate is None:
                    raise
                print_console_safe(
                    f"[Query {query_website_id}][Final Fallback] "
                    f"local_consensus_after_llm_error owner={fallback_candidate['owner_name']} "
                    f"error={exc}"
                )
                final_result = build_unresolved_final_result(
                    "The final LLM identification request failed, so the answer falls back "
                    "to the strongest locally derived owner consensus."
                )

        if should_use_local_answer_overrides(self.retrieval_termination_policy):
            candidate_result = apply_owner_consensus_fallback(final_result, owner_candidates)
            reasoning_metrics["consensus_fallback_applied"] = candidate_result != final_result
            final_result = candidate_result

            candidate_result = apply_query_self_identity_fallback(
                final_result,
                owner_candidates,
                query_self_candidate,
            )
            reasoning_metrics["query_self_identity_fallback_applied"] = candidate_result != final_result
            final_result = candidate_result

            candidate_result = apply_owner_name_canonicalization(
                final_result,
                query_info=query_info,
                query_self_candidate=query_self_candidate,
                owner_candidates=owner_candidates,
            )
            reasoning_metrics["owner_canonicalization_applied"] = candidate_result != final_result
            final_result = candidate_result

        has_retrieval_evidence = bool(memory_paths)
        has_query_self_signal = query_self_candidate is not None
        if has_retrieval_evidence and has_query_self_signal:
            reasoning_mode = "hybrid"
        elif has_retrieval_evidence:
            reasoning_mode = "meta_path_retrieval"
        elif has_query_self_signal:
            reasoning_mode = "query_self_identity"
        else:
            reasoning_mode = "llm_direct"

        reasoning_metrics["requested_meta_path_counts"] = dict(
            sorted(requested_meta_path_counts.items())
        )
        reasoning_metrics["retrieved_path_counts_by_meta_path"] = dict(
            sorted(retrieved_path_counts_by_meta_path.items())
        )
        reasoning_metrics["retrieved_path_count"] = len(memory_paths)
        reasoning_metrics["owner_candidate_count"] = len(owner_candidates)
        reasoning_metrics["total_retrieval_rounds"] = (
            int(reasoning_metrics["bootstrap_retrieval_rounds"])
            + int(reasoning_metrics["dynamic_retrieval_rounds"])
        )
        reasoning_metrics["used_meta_paths"] = sorted(
            {
                *requested_meta_path_counts.keys(),
                *retrieved_path_counts_by_meta_path.keys(),
            }
        )
        reasoning_metrics["reasoning_mode"] = reasoning_mode
        reasoning_metrics["dynamic_stop_reason"] = dynamic_stop_reason
        reasoning_metrics["continue_on_empty_retrieval"] = self.continue_on_empty_retrieval
        reasoning_metrics["empty_retrieval_failure_count"] = len(empty_retrieval_failures)
        reasoning_metrics["empty_retrieval_failures"] = empty_retrieval_failures
        reasoning_metrics["dynamic_round_traces"] = dynamic_round_traces
        reasoning_metrics["elapsed_seconds"] = time.perf_counter() - started_at
        llm_metrics = self.llm.collect_metrics_since(llm_metrics_cursor)
        return {
            "query_info": query_info,
            "related_websites_context": related_websites_context,
            "owner_candidate_summary": owner_candidate_summary,
            "final_result": final_result,
            "memory_paths": memory_paths,
            "reasoning_metrics": reasoning_metrics,
            "llm_metrics": llm_metrics,
        }


def build_debug_response_fn():
    def respond(prompt: str) -> str:
        if (
            "Next, you need to identify the owner of the query website" in prompt
            or "Owner candidate summary:" in prompt
        ):
            owners = extract_known_owners(prompt)
            if owners:
                owner_name = Counter(owners).most_common(1)[0][0]
                owner_tags = extract_owner_tags(prompt)
                tag_text = ", ".join(owner_tags) if owner_tags else "None"
                return (
                    f"Owner Name: {owner_name}; Tags: {tag_text}; Reason: "
                    "The retrieved evidence contains explicit owner information for related websites."
                )
            return (
                "Owner Name: None; Tags: None; Reason: "
                "No retrieved website exposes a known owner in the available evidence."
            )

        query_id = extract_query_id(prompt)
        related_info = extract_related_info(prompt)
        if extract_known_owners(related_info):
            return "Yes"
        if query_id and "only the query asset identifier" in prompt.lower():
            return (
                f"No, further retrieval is needed: {{ID: {query_id}, Path: same primary domain}}, "
                f"{{ID: {query_id}, Path: similar webpage content}}"
            )

        domain = extract_prompt_field(prompt, "domain name")
        asn = extract_prompt_field(prompt, "ASN")
        bgp_prefix = extract_prompt_field(prompt, "BGP prefix")
        c_block = extract_prompt_field(prompt, "IP C-block")
        city = extract_city_field(prompt)
        html_text = extract_prompt_field(prompt, "webpage text")

        if query_id and not should_use_html_similarity(html_text):
            if c_block and c_block.lower() != "none":
                return f"No, further retrieval is needed: {{ID: {query_id}, Path: same IP C-block}}"
            if bgp_prefix and bgp_prefix.lower() != "none":
                return f"No, further retrieval is needed: {{ID: {query_id}, Path: same BGP prefix}}"
            if domain and domain.lower() != "none":
                return f"No, further retrieval is needed: {{ID: {query_id}, Path: same primary domain}}"
            if asn and asn.lower() != "none":
                return f"No, further retrieval is needed: {{ID: {query_id}, Path: same ASN}}"
        if query_id and domain and domain.lower() != "none":
            return f"No, further retrieval is needed: {{ID: {query_id}, Path: same primary domain}}"
        if query_id and should_use_html_similarity(html_text):
            return f"No, further retrieval is needed: {{ID: {query_id}, Path: similar webpage content}}"
        if query_id and c_block and c_block.lower() != "none":
            return f"No, further retrieval is needed: {{ID: {query_id}, Path: same IP C-block}}"
        if query_id and bgp_prefix and bgp_prefix.lower() != "none":
            return f"No, further retrieval is needed: {{ID: {query_id}, Path: same BGP prefix}}"
        if query_id and asn and asn.lower() != "none":
            return f"No, further retrieval is needed: {{ID: {query_id}, Path: same ASN}}"
        if query_id and city and city.lower() != "none":
            return f"No, further retrieval is needed: {{ID: {query_id}, Path: same IP-geolocated city}}"
        return "Yes"

    return respond


def extract_prompt_field(prompt: str, field_name: str) -> Optional[str]:
    pattern = rf"{re.escape(field_name)}:\s*(.+?)(?:,|\n|\.)"
    match = re.search(pattern, prompt, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    return match.group(1).strip()


def extract_query_id(prompt: str) -> Optional[str]:
    match = re.search(
        r"query website with ID:\s*(.+?)(?:,|\n)",
        prompt,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not match:
        match = re.search(
            r"query asset with ID:\s*(.+?)(?:,|\n)",
            prompt,
            flags=re.IGNORECASE | re.DOTALL,
        )
    if not match:
        match = re.search(
            r"query asset identifier(?:\s*\([^)]*\))?:\s*(.+?)(?:\n|$)",
            prompt,
            flags=re.IGNORECASE | re.DOTALL,
        )
    if not match:
        match = re.search(r"Query website ID:\s*(.+?)(?:\n|$)", prompt, flags=re.IGNORECASE)
    if not match:
        match = re.search(r"Query asset ID:\s*(.+?)(?:\n|$)", prompt, flags=re.IGNORECASE)
    return clean_prompt_record_id(match.group(1)) if match else None


def extract_city_field(prompt: str) -> Optional[str]:
    match = re.search(
        r"city where the IP is located:\s*(.+?)(?:\n|\.)",
        prompt,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not match:
        match = re.search(r"Query website city:\s*(.+?)(?:\n|$)", prompt, flags=re.IGNORECASE)
    if not match:
        match = re.search(r"Query asset city:\s*(.+?)(?:\n|$)", prompt, flags=re.IGNORECASE)
    return match.group(1).strip() if match else None


def extract_related_info(prompt: str) -> str:
    marker = "The following is the information about other websites related to the query website:"
    if marker in prompt:
        return prompt.split(marker, maxsplit=1)[-1]

    marker = "The following is the information about other records related to the query website:"
    if marker in prompt:
        return prompt.split(marker, maxsplit=1)[-1]

    marker = "The following is the information about other records related to the query asset:"
    if marker in prompt:
        return prompt.split(marker, maxsplit=1)[-1]

    related_marker = "Related websites information:"
    if related_marker in prompt:
        return prompt.split(related_marker, maxsplit=1)[-1]

    related_marker = "Related records information:"
    if related_marker in prompt:
        return prompt.split(related_marker, maxsplit=1)[-1]
    return ""


def should_use_html_similarity(html_text: Optional[str]) -> bool:
    if not html_text:
        return False

    normalized = html_text.strip().lower()
    if normalized in {"login", "sign in", "log in"}:
        return False
    if len(normalized) < 15:
        return False
    return len(normalized.split()) >= 3


def extract_known_owners(text: str) -> List[str]:
    owners = []
    for match in KNOWN_OWNER_PATTERN.finditer(text):
        owner = match.group("owner").strip()
        if owner.lower() != "unknown":
            owners.append(owner)
    return owners


def extract_owner_tags(text: str) -> Tuple[str, ...]:
    for match in OWNER_TAG_PATTERN.finditer(text):
        tag_parts = [part.strip() for part in match.group("tags").split(",") if part.strip()]
        if tag_parts:
            return tuple(tag_parts)
    return ()


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MetaRAG dataset-driven prototype")
    parser.add_argument(
        "--data",
        default=str(Path("data") / "example_websites.jsonl"),
        help="Path to a dataset file in json, jsonl, csv, or tsv format.",
    )
    parser.add_argument(
        "--query-id",
        default=None,
        help="Record ID to identify. If omitted, the first record from the preferred query split is used.",
    )
    parser.add_argument(
        "--query-split",
        default=DEFAULT_QUERY_SPLIT_PRIORITY[0],
        help="Preferred split to choose a default query record from.",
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
        help="Override the provider base URL, for example when using an OpenAI-compatible relay API.",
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
        "--list-queries",
        action="store_true",
        help="List candidate query website IDs and exit.",
    )
    parser.add_argument(
        "--disable-meta-paths",
        nargs="*",
        default=[],
        choices=META_PATH_ORDER,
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
    return parser


def create_llm(
    backend: str,
    provider: str,
    model: Optional[str],
    base_url: Optional[str],
    timeout_seconds: int = DEFAULT_LLM_TIMEOUT_SECONDS,
    max_retries: int = DEFAULT_LLM_MAX_RETRIES,
    retry_backoff_seconds: float = DEFAULT_LLM_RETRY_BACKOFF_SECONDS,
) -> MetaRAG_LLM:
    if backend == "debug":
        return MetaRAG_LLM(
            provider="debug",
            model_name="debug-backend",
            response_fn=build_debug_response_fn(),
        )
    return MetaRAG_LLM(
        provider=provider,
        model_name=model or PROVIDER_DEFAULT_MODELS.get(provider),
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        retry_backoff_seconds=retry_backoff_seconds,
    )


def choose_query_id(records, explicit_query_id: Optional[str], preferred_split: str) -> str:
    if explicit_query_id:
        return explicit_query_id

    priority = [preferred_split] + [split for split in DEFAULT_QUERY_SPLIT_PRIORITY if split != preferred_split]
    query_ids = select_query_ids(records, preferred_splits=priority)
    if not query_ids:
        raise ValueError("No query websites are available in the dataset.")
    return query_ids[0]


def print_dataset_summary(summary: Dict[str, object]) -> None:
    print("[Dataset Summary]")
    print(f"Records: {summary['num_records']}")
    print(f"Labeled records: {summary['labeled_records']}")
    print(f"Records with HTML: {summary['records_with_html']}")
    print(f"Records with IP: {summary['records_with_ip']}")
    print(f"Records with domain: {summary['records_with_domain']}")
    print(f"Split counts: {summary['split_counts']}")


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    records = load_website_records(args.data)
    summary = summarize_records(records)
    print_dataset_summary(summary)

    query_candidates = select_query_ids(
        records,
        preferred_splits=[args.query_split] + [
            split for split in DEFAULT_QUERY_SPLIT_PRIORITY if split != args.query_split
        ],
    )
    if args.list_queries:
        print("[Query Candidates]")
        for website_id in query_candidates:
            print(website_id)
        return

    query_id = choose_query_id(records, args.query_id, args.query_split)
    graph_build_started_at = time.perf_counter()
    kg = build_graph_from_records(
        records,
        hide_labels_for=args.hide_splits,
        build_html_similarity=not args.disable_html_similarity,
        input_identifier_field=args.query_input_field,
    )
    graph_build_elapsed = time.perf_counter() - graph_build_started_at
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
    result = engine.identify(query_id)

    print("[Run Summary]")
    print(f"Dataset file: {args.data}")
    print(f"Query ID: {query_id}")
    print(f"LLM-facing query input field: {args.query_input_field}")
    print(f"Query context mode: {args.query_context_mode}")
    print(f"Hidden splits: {tuple(args.hide_splits)}")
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
    print(f"Build time (s): {graph_build_elapsed:.3f}")
    print(f"Nodes: {graph_stats['node_count']}")
    print(f"Edges: {graph_stats['edge_count']}")
    print(f"Node type counts: {graph_stats['node_type_counts']}")
    print(f"Relation counts: {graph_stats['relation_counts']}")
    print(f"Approx serialized size (bytes): {graph_stats['serialized_size_bytes']}")
    print("[Reasoning Metrics]")
    print(result["reasoning_metrics"])
    print("[LLM Metrics]")
    print(result["llm_metrics"])
    print("[Final Result]")
    print_console_safe(result["final_result"])


if __name__ == "__main__":
    main()
