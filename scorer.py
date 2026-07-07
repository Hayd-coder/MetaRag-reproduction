import ipaddress
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

from config import DECAY_FACTOR, M3_MAX_IP_DISTANCE, META_PATH_SCORES
from knowledge_graph import PathSegment, RetrievedPath


MAX_DISTINCT_PATH_SCORES_PER_WEBSITE = 3


def calculate_gamma(ip1_str, ip2_str):
    try:
        ip1_int = int(ipaddress.IPv4Address(ip1_str))
        ip2_int = int(ipaddress.IPv4Address(ip2_str))
        gamma = 1.0 - (abs(ip1_int - ip2_int) / M3_MAX_IP_DISTANCE)
        return max(0.0, min(1.0, gamma))
    except (ipaddress.AddressValueError, TypeError):
        return 0.5


def normalize_path_segments(path_segments: Iterable[PathSegment]) -> List[PathSegment]:
    normalized: List[PathSegment] = []
    for segment in path_segments:
        if (
            normalized
            and normalized[-1].meta_path == segment.meta_path
            and normalized[-1].description == segment.description
        ):
            continue
        normalized.append(segment)
    return normalized


def build_path_signature(path_segments: Iterable[PathSegment]) -> Tuple[Tuple[str, str], ...]:
    normalized_segments = normalize_path_segments(path_segments)
    return tuple(
        (segment.meta_path, segment.description)
        for segment in normalized_segments
    )


def calculate_path_score(path_segments: Iterable[PathSegment]) -> float:
    normalized_segments = normalize_path_segments(path_segments)
    if not normalized_segments:
        return 0.0

    numerator = 0.0
    denominator = 0.0

    for index, segment in enumerate(normalized_segments):
        meta_type = segment.meta_path
        base_score = META_PATH_SCORES.get(meta_type, 1.0)
        adjustment = 1.0
        if meta_type == "m3":
            adjustment = calculate_gamma(segment.ip1, segment.ip2)

        weight = DECAY_FACTOR ** index
        numerator += weight * base_score * adjustment
        denominator += weight

    return numerator / denominator if denominator > 0 else 0.0


def aggregate_website_scores(paths: Iterable[RetrievedPath]) -> List[Dict[str, object]]:
    grouped_paths: Dict[str, List[RetrievedPath]] = defaultdict(list)
    for path in paths:
        grouped_paths[path.end_website_id].append(path)

    aggregated = []
    for website_id, website_paths in grouped_paths.items():
        signature_to_score: Dict[Tuple[Tuple[str, str], ...], float] = {}
        for path in website_paths:
            path_signature = build_path_signature(path.segments)
            path_score = calculate_path_score(path.segments)
            best_score = signature_to_score.get(path_signature)
            if best_score is None or path_score > best_score:
                signature_to_score[path_signature] = path_score

        distinct_path_scores = sorted(signature_to_score.values(), reverse=True)
        exemplar_path = website_paths[0]
        aggregated.append(
            {
                "website_id": website_id,
                "score": sum(distinct_path_scores[:MAX_DISTINCT_PATH_SCORES_PER_WEBSITE]),
                "paths": website_paths,
                "path_scores": distinct_path_scores,
                "owner_name": exemplar_path.owner_name,
                "owner_tags": exemplar_path.owner_tags,
                "visible_owner": bool(exemplar_path.owner_name),
            }
        )

    aggregated.sort(
        key=lambda item: (
            -int(bool(item.get("visible_owner"))),
            -item["score"],
            item["website_id"],
        )
    )
    return aggregated


def get_top_k_websites(paths: Iterable[RetrievedPath], k: int) -> List[Dict[str, object]]:
    return aggregate_website_scores(paths)[:k]
