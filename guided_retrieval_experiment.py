from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from config import (
    DEFAULT_HIDDEN_SPLITS,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_BACKEND,
    DEFAULT_LLM_MAX_RETRIES,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_LLM_RETRY_BACKOFF_SECONDS,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    MAX_RELATED_WEBSITES,
)
from dataset import (
    INPUT_IDENTIFIER_FIELDS,
    WebsiteRecord,
    build_graph_from_records,
    load_website_records,
    normalize_split_name,
    summarize_records,
)
from evaluate_metarag import (
    build_path_trace_record,
    compare_owner_names,
    compare_owner_names_relaxed,
    derive_row_status,
    json_dumps_compact,
    materialize_result_rows,
    select_eval_records,
    summarize_path_preview,
    summarize_results,
    write_path_trace_jsonl,
    write_results_csv,
)
from main import (
    META_PATH_ORDER,
    QUERY_CONTEXT_MODES,
    aggregate_owner_candidates,
    build_evidence_items,
    build_owner_candidate_summary,
    canonicalize_owner_surface,
    compact_owner_key,
    create_llm,
    extract_final_owner_name,
    has_direct_identity_support,
    has_only_weak_infrastructure_candidates,
    has_same_domain_support,
    is_plausible_owner_surface,
    increment_meta_path_counter,
    merge_paths_from_step,
    merge_query_self_owner_candidate,
    owner_is_supported_by_query_html,
    print_console_safe,
    refresh_retrieval_state,
    surface_matches_domain,
)
from scorer import get_top_k_websites


GUIDED_STRATEGIES = ("identity-first", "all-start-paths")
FINAL_DECISION_MODES = ("guided", "llm")
SELF_SIGNAL_MODES = ("conservative", "broad")
DIRECT_META_PATHS = ("m1", "m2")
INFRA_META_PATHS = ("m3", "m5", "m6", "m4")
DIRECT_ASSOCIATION_PREFIXES = (
    "same primary domain:",
    "similar webpage content:",
    "query webpage",
)
WEAK_INFRASTRUCTURE_ASSOCIATION_PREFIXES = (
    "same ip c-block:",
    "same bgp prefix:",
    "same asn:",
    "same ip-geolocated city:",
)
TITLE_SPLIT_PATTERN = re.compile(r"\s*(?:[|]| - |\u2013|\u2014| :: | : )\s*")
GENERIC_TITLE_WORDS = {
    "about",
    "contact",
    "home",
    "homepage",
    "index",
    "login",
    "more",
    "news",
    "privacy",
    "privacypolicy",
    "signin",
    "signup",
    "welcome",
}


def print_dataset_summary(summary: Dict[str, object]) -> None:
    print("[Dataset Summary]")
    print(f"Records: {summary['num_records']}")
    print(f"Labeled records: {summary['labeled_records']}")
    print(f"Records with HTML: {summary['records_with_html']}")
    print(f"Records with IP: {summary['records_with_ip']}")
    print(f"Records with domain: {summary['records_with_domain']}")
    print(f"Split counts: {summary['split_counts']}")


def normalize_query_id(value: object) -> str:
    return str(value or "").strip()


def load_query_ids_from_csv(path: str | Path) -> List[str]:
    query_ids: List[str] = []
    seen = set()
    with Path(path).open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or "query_id" not in reader.fieldnames:
            raise ValueError(f"{path} must contain a query_id column.")
        for row in reader:
            query_id = normalize_query_id(row.get("query_id"))
            if query_id and query_id not in seen:
                query_ids.append(query_id)
                seen.add(query_id)
    return query_ids


def filter_records_by_ids(records: Sequence[WebsiteRecord], query_ids: Sequence[str]) -> List[WebsiteRecord]:
    records_by_id = {record.website_id: record for record in records}
    selected: List[WebsiteRecord] = []
    missing: List[str] = []
    for query_id in query_ids:
        record = records_by_id.get(query_id)
        if record is None:
            missing.append(query_id)
            continue
        selected.append(record)
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(f"Unknown query IDs in baseline file: {preview}")
    return selected


def filter_meta_paths(meta_paths: Sequence[str], disabled_meta_paths: Sequence[str]) -> Tuple[str, ...]:
    disabled = set(disabled_meta_paths)
    return tuple(meta_path for meta_path in meta_paths if meta_path not in disabled)


def candidate_has_association_prefix(candidate: Dict[str, object], prefixes: Sequence[str]) -> bool:
    for association in candidate.get("associations", ()) or ():
        normalized = str(association or "").strip().lower()
        if normalized.startswith(tuple(prefix.lower() for prefix in prefixes)):
            return True
    return False


def candidate_only_has_weak_infra(candidate: Dict[str, object]) -> bool:
    associations = [str(item or "").strip().lower() for item in candidate.get("associations", ()) or ()]
    if not associations:
        return False
    return all(
        association.startswith(tuple(prefix.lower() for prefix in WEAK_INFRASTRUCTURE_ASSOCIATION_PREFIXES))
        for association in associations
    )


def title_candidate_surface_is_useful(surface: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", "", surface.casefold())
    if not normalized or normalized in GENERIC_TITLE_WORDS:
        return False
    if normalized.isdigit():
        return False
    if surface.casefold().startswith(("get access", "click here", "read more")):
        return False
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'.&/-]*", surface)
    if not words:
        return False
    if len(words) > 8:
        return False
    return is_plausible_owner_surface(surface)


def add_title_candidate(
    candidates: Dict[str, Dict[str, object]],
    surface: str,
    score: float,
    association: str,
    query_id: str,
) -> None:
    surface = str(surface or "")
    surface = surface.replace("\u00a9", " Copyright ")
    surface = re.sub(
        r"^[?\s]*(?:copyright\s*)?(?:\d{4}(?:\s*[-/]\s*\d{4})?)?[,.\s]*",
        "",
        surface,
        flags=re.IGNORECASE,
    )
    surface = re.sub(r"^[?\s]+", "", surface)
    owner_name = canonicalize_owner_surface(surface)
    if not title_candidate_surface_is_useful(owner_name):
        return

    key = compact_owner_key(owner_name)
    if not key:
        return

    existing = candidates.get(key)
    if existing is None or float(existing["score"]) < score:
        candidates[key] = {
            "owner_name": owner_name,
            "score": score,
            "website_ids": (query_id,),
            "support_count": 1,
            "associations": (association,),
            "owner_tags": (),
        }


def infer_broad_query_self_candidates(
    query_id: str,
    query_info: Dict[str, object],
) -> List[Dict[str, object]]:
    html_text = " ".join(str(query_info.get("html") or "").split())
    if not html_text:
        return []

    candidates: Dict[str, Dict[str, object]] = {}
    segments = [segment.strip(" \t\r\n-:;,.") for segment in TITLE_SPLIT_PATTERN.split(html_text)]
    segments = [segment for segment in segments if segment]

    if segments:
        add_title_candidate(
            candidates,
            segments[0],
            4.6,
            "query webpage title lead phrase",
            query_id,
        )
        for index, segment in enumerate(segments[1:4], start=2):
            score = 4.4 if len(segment.split()) <= 3 else 3.9
            add_title_candidate(
                candidates,
                segment,
                score,
                f"query webpage title segment {index}",
                query_id,
            )

    extraction_patterns = (
        (r"\bWelcome to\s+(?P<name>[A-Za-z0-9][A-Za-z0-9 .&'/-]{1,70})", 5.0, "query webpage welcome title entity"),
        (r"\bCareers at\s+(?P<name>[A-Za-z0-9][A-Za-z0-9 .&'/-]{1,50})", 5.0, "query webpage careers title entity"),
        (r"\bMy\s+(?P<name>[A-Za-z0-9][A-Za-z0-9 .&'/-]{1,50})", 4.9, "query webpage my-title entity"),
        (r"\bon behalf of\s+(?P<name>[A-Za-z0-9][A-Za-z0-9 .&'/-]{1,50})", 5.0, "query webpage behalf-of entity"),
        (r"\bNeed help with\s+(?P<name>[A-Za-z0-9][A-Za-z0-9 .&'/-]{1,70})\?", 5.0, "query webpage help-title entity"),
        (r"\bDownload\s+(?P<name>[A-Za-z0-9][A-Za-z0-9 .&'/-]{1,50})", 4.8, "query webpage download-title entity"),
        (r"\bPopular on\s+(?P<name>[A-Za-z0-9][A-Za-z0-9 .&'/-]{1,50})", 4.8, "query webpage popular-title entity"),
        (r"\bTop Software at\s+(?P<name>[A-Za-z0-9][A-Za-z0-9 .&'/-]{1,50})", 4.8, "query webpage marketplace-title entity"),
        (r"\bHow\s+(?P<name>[A-Za-z0-9][A-Za-z0-9 .&'/-]{1,50})\s+supports\b", 4.8, "query webpage how-title entity"),
        (r"^\s*Home\s*[?/-]\s*(?P<name>[A-Za-z0-9][A-Za-z0-9 .&'/-]{1,50})", 4.8, "query webpage home-title entity"),
        (r"^(?P<name>[A-Za-z0-9][A-Za-z0-9 .&'/-]{1,50})\s+Find a Job\b", 4.8, "query webpage job-title entity"),
        (r"^(?P<name>[A-Za-z0-9][A-Za-z0-9 .&'/-]{1,50}):\s+Serving\b", 4.8, "query webpage serving-title entity"),
    )
    for pattern, score, association in extraction_patterns:
        for match in re.finditer(pattern, html_text, flags=re.IGNORECASE):
            add_title_candidate(
                candidates,
                match.group("name"),
                score,
                association,
                query_id,
            )

    for segment in segments[:3]:
        if "," not in segment:
            continue
        tail = segment.rsplit(",", maxsplit=1)[-1].strip(" ?.!:;")
        if tail and tail == tail.lower() and not re.fullmatch(r"[a-z]{2,6}", tail):
            continue
        add_title_candidate(
            candidates,
            tail,
            4.7,
            "query webpage comma-tail title entity",
            query_id,
        )

    news_match = re.search(r"^\s*(?P<name>[A-Za-z][A-Za-z0-9&'. -]{1,40}?)\s+News\b", html_text)
    if news_match:
        add_title_candidate(
            candidates,
            news_match.group("name"),
            4.1,
            "query webpage news title phrase",
            query_id,
        )

    live_match = re.search(r"^\s*Live\s+(?P<name>[A-Za-z][A-Za-z0-9&'. -]{1,32}?)\s+", html_text)
    if live_match:
        add_title_candidate(
            candidates,
            live_match.group("name"),
            4.0,
            "query webpage live title phrase",
            query_id,
        )

    return sorted(
        candidates.values(),
        key=lambda item: (-float(item["score"]), str(item["owner_name"])),
    )


def merge_owner_candidates(
    owner_candidates: Sequence[Dict[str, object]],
    extra_candidates: Sequence[Dict[str, object]],
) -> List[Dict[str, object]]:
    merged = [dict(candidate) for candidate in owner_candidates]
    index_by_key = {
        compact_owner_key(candidate.get("owner_name")): index
        for index, candidate in enumerate(merged)
        if compact_owner_key(candidate.get("owner_name"))
    }

    for extra in extra_candidates:
        key = compact_owner_key(extra.get("owner_name"))
        if not key:
            continue
        existing_index = index_by_key.get(key)
        if existing_index is None:
            index_by_key[key] = len(merged)
            merged.append(dict(extra))
            continue

        existing = merged[existing_index]
        existing["score"] = float(existing.get("score") or 0.0) + float(extra.get("score") or 0.0)
        existing["website_ids"] = tuple(
            dict.fromkeys(tuple(existing.get("website_ids", ())) + tuple(extra.get("website_ids", ())))
        )
        existing["support_count"] = len(set(existing["website_ids"]))
        existing["associations"] = tuple(
            dict.fromkeys(tuple(existing.get("associations", ())) + tuple(extra.get("associations", ())))
        )
        existing["owner_tags"] = tuple(existing.get("owner_tags", ()))

    merged.sort(
        key=lambda item: (
            -float(item.get("score") or 0.0),
            -int(item.get("support_count") or 0),
            str(item.get("owner_name") or ""),
        )
    )
    return merged


def adjusted_candidate_score(
    candidate: Dict[str, object],
    query_info: Dict[str, object],
    query_self_candidate: Optional[Dict[str, object]],
) -> Tuple[float, List[str]]:
    owner_name = str(candidate.get("owner_name") or "")
    score = float(candidate.get("score") or 0.0)
    reasons: List[str] = [f"base={score:.3f}"]

    if has_same_domain_support(candidate):
        score += 1.25
        reasons.append("+same_domain")

    if candidate_has_association_prefix(candidate, ("similar webpage content:",)):
        score += 1.0
        reasons.append("+similar_html")

    if has_direct_identity_support(candidate):
        score += 0.75
        reasons.append("+direct_identity_path")

    if candidate_has_association_prefix(candidate, ("query webpage title",)):
        score += 1.4
        reasons.append("+query_title_candidate")

    if owner_is_supported_by_query_html(owner_name, str(query_info.get("html") or "")):
        score += 1.35
        reasons.append("+query_html_mentions_owner")

    if surface_matches_domain(owner_name, str(query_info.get("domain") or "")):
        score += 0.9
        reasons.append("+matches_query_domain")

    if query_self_candidate and compact_owner_key(owner_name) == compact_owner_key(
        query_self_candidate.get("owner_name")
    ):
        score += 2.0
        reasons.append("+query_self_identity")

    support_count = int(candidate.get("support_count") or 0)
    if support_count > 1:
        support_bonus = min(0.6, 0.15 * support_count)
        score += support_bonus
        reasons.append(f"+multi_support({support_count})")

    if candidate_only_has_weak_infra(candidate):
        score -= 2.25
        reasons.append("-weak_infra_only")

    return score, reasons


def select_guided_owner_candidate(
    owner_candidates: Sequence[Dict[str, object]],
    query_info: Dict[str, object],
    query_self_candidate: Optional[Dict[str, object]],
) -> Tuple[Optional[Dict[str, object]], Dict[str, object]]:
    if not owner_candidates:
        return None, {
            "decision": "no_owner_candidates",
            "candidate_scores": [],
        }

    scored_candidates: List[Dict[str, object]] = []
    for candidate in owner_candidates:
        adjusted_score, reasons = adjusted_candidate_score(candidate, query_info, query_self_candidate)
        scored = dict(candidate)
        scored["guided_score"] = round(adjusted_score, 3)
        scored["guided_score_reasons"] = reasons
        scored_candidates.append(scored)

    scored_candidates.sort(
        key=lambda item: (
            -float(item.get("guided_score") or 0.0),
            -int(candidate_has_association_prefix(item, DIRECT_ASSOCIATION_PREFIXES)),
            int(candidate_only_has_weak_infra(item)),
            str(item.get("owner_name") or ""),
        )
    )
    top = scored_candidates[0]
    second = scored_candidates[1] if len(scored_candidates) > 1 else None
    margin = (
        float(top.get("guided_score") or 0.0) - float(second.get("guided_score") or 0.0)
        if second
        else None
    )
    return top, {
        "decision": "guided_score_ranking",
        "selected_owner": top.get("owner_name"),
        "score_margin": round(margin, 3) if margin is not None else None,
        "candidate_scores": [
            {
                "owner_name": candidate.get("owner_name"),
                "raw_score": round(float(candidate.get("score") or 0.0), 3),
                "guided_score": candidate.get("guided_score"),
                "support_count": candidate.get("support_count"),
                "associations": list(candidate.get("associations", ()) or ()),
                "score_reasons": candidate.get("guided_score_reasons"),
            }
            for candidate in scored_candidates[:8]
        ],
    }


class GuidedMetaRAGEngine:
    def __init__(
        self,
        kg,
        llm=None,
        max_related_websites: int = MAX_RELATED_WEBSITES,
        disabled_meta_paths: Sequence[str] = (),
        strategy: str = "identity-first",
        query_context_mode: str = "paper-ip-key",
        final_decision_mode: str = "guided",
        self_signal_mode: str = "conservative",
        expand_top_k: int = 0,
    ) -> None:
        if strategy not in GUIDED_STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy}")
        if query_context_mode not in QUERY_CONTEXT_MODES:
            raise ValueError(f"Unknown query context mode: {query_context_mode}")
        if final_decision_mode not in FINAL_DECISION_MODES:
            raise ValueError(f"Unknown final decision mode: {final_decision_mode}")
        if self_signal_mode not in SELF_SIGNAL_MODES:
            raise ValueError(f"Unknown self signal mode: {self_signal_mode}")

        self.kg = kg
        self.llm = llm
        self.max_related_websites = max_related_websites
        self.disabled_meta_paths = tuple(disabled_meta_paths or ())
        self.strategy = strategy
        self.query_context_mode = query_context_mode
        self.final_decision_mode = final_decision_mode
        self.self_signal_mode = self_signal_mode
        self.expand_top_k = max(0, int(expand_top_k))

    def _run_retrieval_round(
        self,
        query_id: str,
        round_index: int,
        phase: str,
        start_ids: Sequence[str],
        meta_paths: Sequence[str],
        memory_paths: Sequence[object],
        requested_meta_path_counts: Counter,
        retrieved_path_counts_by_meta_path: Counter,
    ) -> Tuple[List[object], List[object], Dict[str, object]]:
        step_paths: List[object] = []
        per_request: List[Dict[str, object]] = []
        enabled_meta_paths = filter_meta_paths(meta_paths, self.disabled_meta_paths)

        for start_id in start_ids:
            for meta_path in enabled_meta_paths:
                requested_meta_path_counts[meta_path] += 1
                paths = self.kg.retrieve_paths(start_id, meta_path)
                increment_meta_path_counter(retrieved_path_counts_by_meta_path, paths)
                step_paths.extend(paths)
                per_request.append(
                    {
                        "start_id": start_id,
                        "meta_path": meta_path,
                        "retrieved_path_count": len(paths),
                    }
                )

        if step_paths:
            memory_paths = merge_paths_from_step(
                query_id=query_id,
                memory_paths=memory_paths,
                current_paths=step_paths,
            )

        return list(memory_paths), step_paths, {
            "round_index": round_index,
            "phase": phase,
            "start_ids": list(start_ids),
            "requested_meta_paths": list(enabled_meta_paths),
            "requests": per_request,
            "retrieved_step_path_count": len(step_paths),
            "decision": "merged" if step_paths else "no_paths",
        }

    def _should_run_infra_round(self, owner_candidates: Sequence[Dict[str, object]]) -> bool:
        if self.strategy == "all-start-paths":
            return True
        if not owner_candidates:
            return True
        if has_only_weak_infrastructure_candidates(owner_candidates):
            return True
        top_candidates = list(owner_candidates[:2])
        if len(top_candidates) >= 2:
            top_score = float(top_candidates[0].get("score") or 0.0)
            second_score = float(top_candidates[1].get("score") or 0.0)
            return abs(top_score - second_score) <= 0.25
        return False

    def identify(self, query_website_id: str) -> Dict[str, object]:
        query_info = self.kg.get_website_info(query_website_id)
        if not query_info:
            raise ValueError(f"Unknown query website: {query_website_id}")

        started_at = time.perf_counter()
        llm_metrics_cursor = self.llm.get_metrics_cursor() if self.llm else 0
        memory_paths: List[object] = []
        evidence_items: List[Dict[str, object]] = []
        owner_candidates: List[Dict[str, object]] = []
        related_websites_context = "None"
        requested_meta_path_counts: Counter = Counter()
        retrieved_path_counts_by_meta_path: Counter = Counter()
        round_traces: List[Dict[str, object]] = []
        empty_retrieval_failures: List[Dict[str, object]] = []
        round_index = 0

        round_index += 1
        memory_paths, step_paths, trace = self._run_retrieval_round(
            query_id=query_website_id,
            round_index=round_index,
            phase="direct_identity_paths",
            start_ids=(query_website_id,),
            meta_paths=DIRECT_META_PATHS,
            memory_paths=memory_paths,
            requested_meta_path_counts=requested_meta_path_counts,
            retrieved_path_counts_by_meta_path=retrieved_path_counts_by_meta_path,
        )
        if not step_paths:
            empty_retrieval_failures.append({"round_index": round_index, "phase": trace["phase"]})
        retrieval_state = refresh_retrieval_state(
            kg=self.kg,
            memory_paths=memory_paths,
            max_related_websites=self.max_related_websites,
            include_raw_ip_evidence=self.query_context_mode != "paper-ip-key",
        )
        evidence_items = retrieval_state["evidence_items"]
        owner_candidates = retrieval_state["owner_candidates"]
        related_websites_context = retrieval_state["related_websites_context"]
        trace["owner_candidates_after"] = owner_candidates[:3]
        round_traces.append(trace)

        if self._should_run_infra_round(owner_candidates):
            round_index += 1
            memory_paths, step_paths, trace = self._run_retrieval_round(
                query_id=query_website_id,
                round_index=round_index,
                phase="infrastructure_backoff_paths",
                start_ids=(query_website_id,),
                meta_paths=INFRA_META_PATHS,
                memory_paths=memory_paths,
                requested_meta_path_counts=requested_meta_path_counts,
                retrieved_path_counts_by_meta_path=retrieved_path_counts_by_meta_path,
            )
            if not step_paths:
                empty_retrieval_failures.append({"round_index": round_index, "phase": trace["phase"]})
            retrieval_state = refresh_retrieval_state(
                kg=self.kg,
                memory_paths=memory_paths,
                max_related_websites=self.max_related_websites,
                include_raw_ip_evidence=self.query_context_mode != "paper-ip-key",
            )
            evidence_items = retrieval_state["evidence_items"]
            owner_candidates = retrieval_state["owner_candidates"]
            related_websites_context = retrieval_state["related_websites_context"]
            trace["owner_candidates_after"] = owner_candidates[:3]
            round_traces.append(trace)

        if self.expand_top_k > 0 and evidence_items:
            expansion_ids = tuple(item["website_id"] for item in evidence_items[: self.expand_top_k])
            round_index += 1
            memory_paths, step_paths, trace = self._run_retrieval_round(
                query_id=query_website_id,
                round_index=round_index,
                phase="top_k_identity_expansion",
                start_ids=expansion_ids,
                meta_paths=DIRECT_META_PATHS,
                memory_paths=memory_paths,
                requested_meta_path_counts=requested_meta_path_counts,
                retrieved_path_counts_by_meta_path=retrieved_path_counts_by_meta_path,
            )
            retrieval_state = refresh_retrieval_state(
                kg=self.kg,
                memory_paths=memory_paths,
                max_related_websites=self.max_related_websites,
                include_raw_ip_evidence=self.query_context_mode != "paper-ip-key",
            )
            evidence_items = retrieval_state["evidence_items"]
            owner_candidates = retrieval_state["owner_candidates"]
            related_websites_context = retrieval_state["related_websites_context"]
            trace["owner_candidates_after"] = owner_candidates[:3]
            round_traces.append(trace)

        owner_candidates, query_self_candidate = merge_query_self_owner_candidate(
            owner_candidates=owner_candidates,
            query_id=query_website_id,
            query_info=query_info,
        )
        broad_query_self_candidates: List[Dict[str, object]] = []
        if self.self_signal_mode == "broad":
            broad_query_self_candidates = infer_broad_query_self_candidates(
                query_id=query_website_id,
                query_info=query_info,
            )
            owner_candidates = merge_owner_candidates(
                owner_candidates,
                broad_query_self_candidates,
            )
        owner_candidate_summary = build_owner_candidate_summary(owner_candidates)
        guided_candidate, decision_trace = select_guided_owner_candidate(
            owner_candidates=owner_candidates,
            query_info=query_info,
            query_self_candidate=query_self_candidate,
        )

        if self.final_decision_mode == "llm":
            if self.llm is None:
                raise ValueError("--final-decision-mode llm requires an LLM backend.")
            final_prompt = self.llm.build_identification_prompt(
                query_info=query_info,
                related_websites_info=related_websites_context,
                owner_candidate_summary=owner_candidate_summary,
                query_context_mode=self.query_context_mode,
            )
            final_result = self.llm.generate(final_prompt, purpose="final_identification")
        elif guided_candidate is not None:
            owner_name = guided_candidate["owner_name"]
            tags = ", ".join(guided_candidate.get("owner_tags") or ()) or "None"
            final_result = (
                f"Owner Name: {owner_name}; Tags: {tags}; Reason: "
                "Guided retrieval ranked this owner highest after prioritizing direct "
                "domain/content evidence, query-page self identity, and down-weighting "
                "weak infrastructure-only neighbors."
            )
        else:
            final_result = (
                "Owner Name: None; Tags: None; Reason: Guided retrieval found no "
                "owner-bearing candidate."
            )

        dynamic_stop_reason = (
            "guided_candidate_selected" if guided_candidate is not None else "guided_no_owner_candidates"
        )
        llm_metrics = self.llm.collect_metrics_since(llm_metrics_cursor) if self.llm else {
            "call_count": 0,
            "purpose_counts": {},
            "total_elapsed_seconds": 0.0,
            "average_elapsed_seconds": 0.0,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "token_tracked_call_count": 0,
            "calls": [],
        }
        reasoning_metrics = {
            "query_input_id": query_info.get("input_id") or query_info.get("id"),
            "bootstrap_meta_paths": [],
            "bootstrap_retrieval_rounds": 0,
            "dynamic_decision_rounds": 0,
            "dynamic_retrieval_rounds": len(round_traces),
            "dynamic_retrieval_request_count": sum(
                len(trace.get("requests") or ()) for trace in round_traces
            ),
            "id_resolution_fallback_count": 0,
            "requested_meta_path_counts": dict(sorted(requested_meta_path_counts.items())),
            "retrieved_path_counts_by_meta_path": dict(
                sorted(retrieved_path_counts_by_meta_path.items())
            ),
            "retrieved_path_count": len(memory_paths),
            "owner_candidate_count": len(owner_candidates),
            "query_self_candidate_found": query_self_candidate is not None,
            "query_self_candidate_name": (
                query_self_candidate.get("owner_name") if query_self_candidate else None
            ),
            "consensus_fallback_applied": False,
            "query_self_identity_fallback_applied": False,
            "owner_canonicalization_applied": False,
            "reasoning_mode": "guided_meta_path_retrieval",
            "dynamic_stop_reason": dynamic_stop_reason,
            "retrieval_termination_policy": f"guided:{self.strategy}:{self.final_decision_mode}",
            "query_context_mode": self.query_context_mode,
            "self_signal_mode": self.self_signal_mode,
            "broad_query_self_candidates": broad_query_self_candidates,
            "continue_on_empty_retrieval": True,
            "empty_retrieval_failure_count": len(empty_retrieval_failures),
            "empty_retrieval_failures": empty_retrieval_failures,
            "dynamic_round_traces": round_traces,
            "guided_decision_trace": decision_trace,
            "total_retrieval_rounds": len(round_traces),
            "used_meta_paths": sorted(
                {
                    *requested_meta_path_counts.keys(),
                    *retrieved_path_counts_by_meta_path.keys(),
                }
            ),
            "elapsed_seconds": time.perf_counter() - started_at,
        }

        return {
            "query_info": query_info,
            "related_websites_context": related_websites_context,
            "owner_candidate_summary": owner_candidate_summary,
            "final_result": final_result,
            "memory_paths": memory_paths,
            "reasoning_metrics": reasoning_metrics,
            "llm_metrics": llm_metrics,
        }


def build_result_row(
    record: WebsiteRecord,
    result: Dict[str, object],
) -> Dict[str, object]:
    query_info = result.get("query_info") or {}
    predicted_owner = extract_final_owner_name(result["final_result"])
    is_correct = compare_owner_names(predicted_owner, record.owner_name)
    is_relaxed_correct = compare_owner_names_relaxed(predicted_owner, record.owner_name)
    reasoning_metrics = result.get("reasoning_metrics") or {}
    llm_metrics = result.get("llm_metrics") or {}
    llm_purpose_counts = llm_metrics.get("purpose_counts") or {}
    memory_paths = result.get("memory_paths") or []
    return {
        "query_id": record.website_id,
        "split": record.split,
        "gold_owner": record.owner_name,
        "predicted_owner": predicted_owner,
        "is_correct": is_correct,
        "is_relaxed_correct": is_relaxed_correct,
        "status": derive_row_status(is_correct, is_relaxed_correct, None),
        "error_message": None,
        "query_url": record.url,
        "query_domain": record.domain,
        "query_ip": record.ip,
        "query_input_id": query_info.get("input_id") or record.website_id,
        "query_city": record.city,
        "retrieval_termination_policy": reasoning_metrics.get("retrieval_termination_policy"),
        "query_context_mode": reasoning_metrics.get("query_context_mode"),
        "continue_on_empty_retrieval": reasoning_metrics.get("continue_on_empty_retrieval"),
        "empty_retrieval_failure_count": reasoning_metrics.get("empty_retrieval_failure_count"),
        "empty_retrieval_failures": json_dumps_compact(
            reasoning_metrics.get("empty_retrieval_failures")
        ),
        "normalized_gold_owner": None,
        "normalized_predicted_owner": None,
        "relaxed_normalized_gold_owner": None,
        "relaxed_normalized_predicted_owner": None,
        "reasoning_mode": reasoning_metrics.get("reasoning_mode"),
        "bootstrap_meta_paths": json_dumps_compact(reasoning_metrics.get("bootstrap_meta_paths")),
        "used_meta_paths": json_dumps_compact(reasoning_metrics.get("used_meta_paths")),
        "bootstrap_retrieval_rounds": reasoning_metrics.get("bootstrap_retrieval_rounds"),
        "dynamic_decision_rounds": reasoning_metrics.get("dynamic_decision_rounds"),
        "dynamic_retrieval_rounds": reasoning_metrics.get("dynamic_retrieval_rounds"),
        "total_retrieval_rounds": reasoning_metrics.get("total_retrieval_rounds"),
        "dynamic_stop_reason": reasoning_metrics.get("dynamic_stop_reason"),
        "dynamic_retrieval_request_count": reasoning_metrics.get(
            "dynamic_retrieval_request_count"
        ),
        "id_resolution_fallback_count": reasoning_metrics.get("id_resolution_fallback_count"),
        "retrieved_path_count": reasoning_metrics.get("retrieved_path_count"),
        "requested_meta_path_counts": json_dumps_compact(
            reasoning_metrics.get("requested_meta_path_counts")
        ),
        "retrieved_path_counts_by_meta_path": json_dumps_compact(
            reasoning_metrics.get("retrieved_path_counts_by_meta_path")
        ),
        "query_self_candidate_found": reasoning_metrics.get("query_self_candidate_found"),
        "query_self_candidate_name": reasoning_metrics.get("query_self_candidate_name"),
        "consensus_fallback_applied": reasoning_metrics.get("consensus_fallback_applied"),
        "query_self_identity_fallback_applied": reasoning_metrics.get(
            "query_self_identity_fallback_applied"
        ),
        "owner_canonicalization_applied": reasoning_metrics.get("owner_canonicalization_applied"),
        "query_elapsed_seconds": reasoning_metrics.get("elapsed_seconds"),
        "llm_call_count": llm_metrics.get("call_count"),
        "llm_dynamic_call_count": llm_purpose_counts.get("dynamic_retrieval", 0),
        "llm_identification_call_count": llm_purpose_counts.get("final_identification", 0),
        "llm_elapsed_seconds": llm_metrics.get("total_elapsed_seconds"),
        "llm_prompt_tokens": llm_metrics.get("prompt_tokens"),
        "llm_completion_tokens": llm_metrics.get("completion_tokens"),
        "llm_total_tokens": llm_metrics.get("total_tokens"),
        "llm_token_tracked_call_count": llm_metrics.get("token_tracked_call_count"),
        "path_trace_preview": json_dumps_compact(summarize_path_preview(memory_paths)),
        "predicted_owner_path_trace_preview": json_dumps_compact(
            summarize_path_preview(memory_paths, predicted_owner=predicted_owner)
        ),
        "owner_candidate_summary": result.get("owner_candidate_summary"),
        "final_result": result["final_result"],
    }


def write_guided_trace_jsonl(output_path: str | Path, rows: Sequence[Dict[str, object]]) -> None:
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_comparison_csv(
    output_path: str | Path,
    records: Sequence[WebsiteRecord],
    result_rows_by_query_id: Dict[str, Dict[str, object]],
    baseline_rows_by_query_id: Dict[str, Dict[str, str]],
) -> None:
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "query_id",
        "gold_owner",
        "baseline_predicted_owner",
        "baseline_status",
        "guided_predicted_owner",
        "guided_status",
        "rescued",
        "regressed",
        "baseline_category",
    ]
    with output_file.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = result_rows_by_query_id.get(record.website_id, {})
            baseline = baseline_rows_by_query_id.get(record.website_id, {})
            baseline_ok = str(baseline.get("status") or "").lower() in {"ok", "relaxed_ok"}
            guided_ok = str(row.get("status") or "").lower() in {"ok", "relaxed_ok"}
            writer.writerow(
                {
                    "query_id": record.website_id,
                    "gold_owner": record.owner_name,
                    "baseline_predicted_owner": baseline.get("predicted_owner"),
                    "baseline_status": baseline.get("status"),
                    "guided_predicted_owner": row.get("predicted_owner"),
                    "guided_status": row.get("status"),
                    "rescued": (not baseline_ok) and guided_ok,
                    "regressed": baseline_ok and (not guided_ok),
                    "baseline_category": baseline.get("category"),
                }
            )


def load_baseline_rows(path: Optional[str | Path]) -> Dict[str, Dict[str, str]]:
    if not path:
        return {}
    rows: Dict[str, Dict[str, str]] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            query_id = normalize_query_id(row.get("query_id"))
            if query_id:
                rows[query_id] = dict(row)
    return rows


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a guided MetaRAG path-scheduling experiment without modifying the original pipeline."
    )
    parser.add_argument("--data", default=str(Path("data") / "example_websites.jsonl"))
    parser.add_argument("--query-splits", nargs="*", default=list(DEFAULT_HIDDEN_SPLITS))
    parser.add_argument("--query-ids", nargs="*", default=None)
    parser.add_argument(
        "--baseline-errors",
        default=None,
        help="Optional CSV with query_id column. Commonly an error-case CSV from the original run.",
    )
    parser.add_argument("--hide-splits", nargs="*", default=list(DEFAULT_HIDDEN_SPLITS))
    parser.add_argument("--disable-html-similarity", action="store_true")
    parser.add_argument("--query-input-field", choices=INPUT_IDENTIFIER_FIELDS, default="ip")
    parser.add_argument("--query-context-mode", choices=QUERY_CONTEXT_MODES, default="paper-ip-key")
    parser.add_argument("--disable-meta-paths", nargs="*", default=[], choices=META_PATH_ORDER)
    parser.add_argument("--strategy", choices=GUIDED_STRATEGIES, default="identity-first")
    parser.add_argument("--final-decision-mode", choices=FINAL_DECISION_MODES, default="guided")
    parser.add_argument(
        "--self-signal-mode",
        choices=SELF_SIGNAL_MODES,
        default="conservative",
        help="Use broad to add short query webpage title/domain phrases as extra owner candidates.",
    )
    parser.add_argument(
        "--expand-top-k",
        type=int,
        default=0,
        help="Optionally expand m1/m2 from top-k retrieved websites after start-node retrieval.",
    )
    parser.add_argument("--backend", choices=("debug", "api"), default=DEFAULT_LLM_BACKEND)
    parser.add_argument("--provider", choices=("deepseek", "openai", "gemini"), default=DEFAULT_LLM_PROVIDER)
    parser.add_argument("--model", default=DEFAULT_LLM_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_LLM_BASE_URL)
    parser.add_argument("--llm-timeout-seconds", type=int, default=DEFAULT_LLM_TIMEOUT_SECONDS)
    parser.add_argument("--llm-max-retries", type=int, default=DEFAULT_LLM_MAX_RETRIES)
    parser.add_argument(
        "--llm-retry-backoff-seconds",
        type=float,
        default=DEFAULT_LLM_RETRY_BACKOFF_SECONDS,
    )
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--shuffle-queries", action="store_true")
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--output-prefix", default=str(Path("data") / "guided_retrieval_experiment"))
    parser.add_argument("--path-trace-limit", type=int, default=0)
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    records = load_website_records(args.data)
    print_dataset_summary(summarize_records(records))

    baseline_rows_by_query_id = load_baseline_rows(args.baseline_errors)
    if args.baseline_errors:
        query_ids = load_query_ids_from_csv(args.baseline_errors)
        eval_records = filter_records_by_ids(records, query_ids)
        if args.max_queries is not None:
            eval_records = eval_records[: max(0, args.max_queries)]
    else:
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
        raise ValueError("No evaluation queries selected.")

    graph_build_started_at = time.perf_counter()
    kg = build_graph_from_records(
        records,
        hide_labels_for=args.hide_splits,
        build_html_similarity=not args.disable_html_similarity,
        input_identifier_field=args.query_input_field,
    )
    graph_build_elapsed = time.perf_counter() - graph_build_started_at
    graph_stats = kg.get_graph_stats()

    llm = None
    if args.final_decision_mode == "llm":
        llm = create_llm(
            args.backend,
            args.provider,
            args.model,
            args.base_url,
            timeout_seconds=args.llm_timeout_seconds,
            max_retries=args.llm_max_retries,
            retry_backoff_seconds=args.llm_retry_backoff_seconds,
        )

    engine = GuidedMetaRAGEngine(
        kg=kg,
        llm=llm,
        disabled_meta_paths=args.disable_meta_paths,
        strategy=args.strategy,
        query_context_mode=args.query_context_mode,
        final_decision_mode=args.final_decision_mode,
        self_signal_mode=args.self_signal_mode,
        expand_top_k=args.expand_top_k,
    )

    print("[Guided Evaluation Setup]")
    print(f"Dataset file: {args.data}")
    print(f"Query count: {len(eval_records)}")
    print(f"Baseline errors: {args.baseline_errors or 'None'}")
    print(f"Query input field: {args.query_input_field}")
    print(f"Query context mode: {args.query_context_mode}")
    print(f"Strategy: {args.strategy}")
    print(f"Final decision mode: {args.final_decision_mode}")
    print(f"Self signal mode: {args.self_signal_mode}")
    print(f"Expand top-k: {args.expand_top_k}")
    print(f"Hide splits: {tuple(args.hide_splits)}")
    print("[Graph Stats]")
    print(f"Build time (s): {graph_build_elapsed:.3f}")
    print(f"Graph nodes: {graph_stats['node_count']}")
    print(f"Graph edges: {graph_stats['edge_count']}")

    result_rows_by_query_id: Dict[str, Dict[str, object]] = {}
    path_trace_rows_by_query_id: Dict[str, Dict[str, object]] = {}
    guided_trace_rows: List[Dict[str, object]] = []

    for index, record in enumerate(eval_records, start=1):
        print(f"[Guided Progress] {index}/{len(eval_records)} query_id={record.website_id}")
        try:
            result = engine.identify(record.website_id)
            row = build_result_row(record, result)
            result_rows_by_query_id[record.website_id] = row
            reasoning_metrics = result.get("reasoning_metrics") or {}
            memory_paths = result.get("memory_paths") or []
            path_trace_rows_by_query_id[record.website_id] = build_path_trace_record(
                query_record=record,
                predicted_owner=row.get("predicted_owner"),
                row_status=str(row.get("status") or "n/a"),
                error_message=None,
                reasoning_metrics=reasoning_metrics,
                memory_paths=memory_paths,
                path_trace_limit=None if args.path_trace_limit == 0 else args.path_trace_limit,
            )
            guided_trace_rows.append(
                {
                    "query_id": record.website_id,
                    "gold_owner": record.owner_name,
                    "predicted_owner": row.get("predicted_owner"),
                    "status": row.get("status"),
                    "query_domain": record.domain,
                    "query_ip": record.ip,
                    "strategy": args.strategy,
                    "final_decision_mode": args.final_decision_mode,
                    "self_signal_mode": args.self_signal_mode,
                    "dynamic_round_traces": reasoning_metrics.get("dynamic_round_traces"),
                    "guided_decision_trace": reasoning_metrics.get("guided_decision_trace"),
                    "broad_query_self_candidates": reasoning_metrics.get(
                        "broad_query_self_candidates"
                    ),
                    "owner_candidate_summary": result.get("owner_candidate_summary"),
                }
            )
            print_console_safe(
                "Query {query_id} | status={status} | gold={gold} | predicted={predicted}".format(
                    query_id=record.website_id,
                    status=row.get("status"),
                    gold=record.owner_name or "None",
                    predicted=row.get("predicted_owner") or "None",
                )
            )
        except Exception as exc:
            print_console_safe(f"[Guided Eval Error] query_id={record.website_id} error={exc}")
            result_rows_by_query_id[record.website_id] = {
                "query_id": record.website_id,
                "split": record.split,
                "gold_owner": record.owner_name,
                "predicted_owner": None,
                "is_correct": None,
                "is_relaxed_correct": None,
                "status": "error",
                "error_message": str(exc),
            }

    result_rows = materialize_result_rows(eval_records, result_rows_by_query_id)
    path_trace_rows = materialize_result_rows(eval_records, path_trace_rows_by_query_id)
    summary = summarize_results(result_rows)

    output_prefix = Path(args.output_prefix)
    csv_output = output_prefix.with_suffix(".csv")
    metrics_output = output_prefix.with_name(output_prefix.name + "_metrics.json")
    path_trace_output = output_prefix.with_name(output_prefix.name + "_paths.jsonl")
    guided_trace_output = output_prefix.with_name(output_prefix.name + "_guided_trace.jsonl")
    comparison_output = output_prefix.with_name(output_prefix.name + "_comparison.csv")

    write_results_csv(csv_output, result_rows)
    write_path_trace_jsonl(path_trace_output, path_trace_rows)
    write_guided_trace_jsonl(guided_trace_output, guided_trace_rows)
    if baseline_rows_by_query_id:
        write_comparison_csv(
            comparison_output,
            eval_records,
            result_rows_by_query_id,
            baseline_rows_by_query_id,
        )

    with metrics_output.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "dataset_file": args.data,
                "query_count": len(eval_records),
                "baseline_errors": args.baseline_errors,
                "query_input_field": args.query_input_field,
                "query_context_mode": args.query_context_mode,
                "strategy": args.strategy,
                "final_decision_mode": args.final_decision_mode,
                "self_signal_mode": args.self_signal_mode,
                "expand_top_k": args.expand_top_k,
                "graph_stats": graph_stats,
                "summary": summary,
            },
            file,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )

    print("[Guided Evaluation Summary]")
    print(f"Queries evaluated: {summary['num_queries']}")
    print(f"Successful queries: {summary['num_successful_queries']}")
    print(f"Correct predictions: {summary['num_correct']}")
    print(f"Relaxed correct predictions: {summary['num_relaxed_correct']}")
    print(f"Strict accuracy: {summary['accuracy']:.3f}" if summary["accuracy"] is not None else "Strict accuracy: N/A")
    print(
        f"Relaxed accuracy: {summary['relaxed_accuracy']:.3f}"
        if summary["relaxed_accuracy"] is not None
        else "Relaxed accuracy: N/A"
    )
    print(f"Dynamic stop reason counts: {summary['dynamic_stop_reason_counts']}")
    print(f"Meta-path request counts: {summary['meta_path_request_counts']}")
    print(f"[Output File] {csv_output}")
    print(f"[Metrics Output] {metrics_output}")
    print(f"[Path Trace Output] {path_trace_output}")
    print(f"[Guided Trace Output] {guided_trace_output}")
    if baseline_rows_by_query_id:
        print(f"[Comparison Output] {comparison_output}")


if __name__ == "__main__":
    main()
