from __future__ import annotations

import argparse
import csv
import ipaddress
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from dataset import normalize_domain_value
from enrich_network_metadata import load_local_pyasn
from knowledge_graph import MetaRAGGraph


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = REPO_ROOT / "ipdb.tsv"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "ipdb_metarag_ready.csv"
DEFAULT_PYASN_DB = REPO_ROOT / "ip_asn_2025_02_25.dat"


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare IP-organization TSV datasets for MetaRAG."
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Primary TSV file to prepare, for example ipdb.tsv.",
    )
    parser.add_argument(
        "--merge-inputs",
        nargs="*",
        default=(),
        help=(
            "Optional extra TSV files to merge into the prepared dataset, "
            "for example ip_org.tsv."
        ),
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Path to the prepared CSV file.",
    )
    parser.add_argument(
        "--pyasn-db",
        default=str(DEFAULT_PYASN_DB),
        help="Path to the pyasn .dat or .dat.gz database file.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional total row limit across all input files for quick debugging runs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for sampling and split assignment.",
    )
    parser.add_argument(
        "--split-strategy",
        choices=("owner", "group"),
        default="owner",
        help=(
            "How to form split groups before assigning train/dev/test. "
            "'owner' matches the MetaRAG paper by splitting records within each owner group. "
            "'group' preserves the legacy behavior that keeps the same domain/prefix/IP together."
        ),
    )
    parser.add_argument(
        "--split-mode",
        choices=("train-test", "train-dev-test"),
        default="train-test",
        help="How to partition records within each split group.",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="Fraction of grouped records assigned to test when --split-mode=train-test.",
    )
    parser.add_argument(
        "--dev-ratio",
        type=float,
        default=0.1,
        help="Fraction of grouped records assigned to dev when --split-mode=train-dev-test.",
    )
    parser.add_argument(
        "--ip-version",
        choices=("all", "ipv4", "ipv6"),
        default="all",
        help="Keep all IPs, or filter to IPv4 / IPv6 only before merging and splitting.",
    )
    parser.add_argument(
        "--dedupe-strategy",
        choices=("prefer-richer", "prefer-first", "prefer-last"),
        default="prefer-richer",
        help="How to resolve duplicate IP rows when multiple inputs contain the same address.",
    )
    parser.add_argument(
        "--max-records-per-owner",
        type=int,
        default=None,
        help=(
            "Optional cap on the number of records kept per owner before split assignment. "
            "Useful for reducing very large owner groups while preserving diversity."
        ),
    )
    parser.add_argument(
        "--shuffle-output-rows",
        action="store_true",
        help=(
            "Shuffle row order before writing the prepared CSV. "
            "This does not change split membership; it only avoids long same-owner runs in file order."
        ),
    )
    parser.add_argument(
        "--output-order-seed",
        type=int,
        default=None,
        help=(
            "Optional seed for output row shuffling. "
            "Defaults to --seed when --shuffle-output-rows is enabled."
        ),
    )
    return parser


def read_tsv_rows(path: Path, remaining_limit: Optional[int] = None) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames:
            raise ValueError(f"TSV file has no header row: {path}")

        rows: List[Dict[str, str]] = []
        for index, row in enumerate(reader):
            if remaining_limit is not None and index >= remaining_limit:
                break
            normalized_row = dict(row)
            normalized_row["__source_file"] = str(path.name)
            rows.append(normalized_row)
        return rows


def load_tsv_rows(
    input_paths: Sequence[Path],
    limit: Optional[int] = None,
) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    rows: List[Dict[str, str]] = []
    source_counts: Dict[str, int] = {}
    remaining = limit

    for path in input_paths:
        file_rows = read_tsv_rows(path, remaining_limit=remaining)
        rows.extend(file_rows)
        source_counts[path.name] = len(file_rows)
        if remaining is not None:
            remaining -= len(file_rows)
            if remaining <= 0:
                break

    return rows, source_counts


def parse_ip_version(ip_text: Optional[str]) -> Optional[int]:
    if not ip_text:
        return None
    try:
        return ipaddress.ip_address(str(ip_text).strip()).version
    except ValueError:
        return None


def filter_rows_by_ip_version(
    rows: Sequence[Dict[str, str]],
    ip_version: str,
) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    if ip_version == "all":
        return list(rows), {"kept": len(rows), "dropped": 0}

    target_version = 4 if ip_version == "ipv4" else 6
    filtered_rows: List[Dict[str, str]] = []
    dropped = 0
    for row in rows:
        version = parse_ip_version(row.get("ip"))
        if version == target_version:
            filtered_rows.append(dict(row))
        else:
            dropped += 1
    return filtered_rows, {"kept": len(filtered_rows), "dropped": dropped}


def lookup_ip_metadata(
    asndb,
    ip: Optional[str],
    fallback_asn: Optional[str] = None,
) -> Dict[str, Optional[str]]:
    if not ip:
        return {
            "asn": fallback_asn or None,
            "bgp_prefix": None,
            "c_block": None,
        }

    try:
        asn, bgp_prefix = asndb.lookup(ip)
    except ValueError:
        asn, bgp_prefix = None, None

    final_asn = str(asn) if asn is not None else (fallback_asn or None)
    return {
        "asn": final_asn,
        "bgp_prefix": bgp_prefix,
        "c_block": MetaRAGGraph.extract_c_block(ip),
    }


def build_legacy_group_key(row: Dict[str, object]) -> str:
    domain = str(row.get("domain") or "").strip()
    if domain:
        return f"domain::{domain}"

    bgp_prefix = str(row.get("bgp_prefix") or "").strip()
    if bgp_prefix:
        return f"prefix::{bgp_prefix}"

    ip = str(row.get("ip") or "").strip()
    if ip:
        return f"ip::{ip}"

    return f"id::{row.get('website_id')}"


def assign_group_based_splits(
    rows: Sequence[Dict[str, object]],
    seed: int,
    split_mode: str = "train-test",
    test_ratio: float = 0.2,
    dev_ratio: float = 0.1,
) -> None:
    group_to_indices: Dict[str, List[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        group_to_indices[build_legacy_group_key(row)].append(index)

    rng = random.Random(seed)
    groups = list(group_to_indices.values())
    rng.shuffle(groups)
    count = len(groups)

    if count == 0:
        return

    if split_mode == "train-test":
        if count == 1:
            num_train = 1
            num_dev = 0
            num_test = 0
        else:
            num_test = max(1, int(round(count * max(0.0, min(1.0, test_ratio)))))
            num_test = min(num_test, count - 1)
            num_train = count - num_test
            num_dev = 0
    else:
        num_train = max(
            1,
            int(
                count
                * (
                    1.0
                    - max(0.0, min(1.0, test_ratio))
                    - max(0.0, min(1.0, dev_ratio))
                )
            ),
        )
        num_dev = max(1, int(count * max(0.0, min(1.0, dev_ratio)))) if count >= 3 else 0
        num_test = count - num_train - num_dev

        if num_test <= 0 and count >= 2:
            num_test = 1
            num_train = max(1, num_train - 1)
        if num_dev <= 0 and count >= 3:
            num_dev = 1
            if num_train > 1:
                num_train -= 1
            elif num_test > 1:
                num_test -= 1

        if num_train + num_dev + num_test > count:
            overflow = num_train + num_dev + num_test - count
            num_train = max(1, num_train - overflow)

    train_cutoff = num_train
    dev_cutoff = num_train + num_dev
    for group in groups[:train_cutoff]:
        for index in group:
            rows[index]["split"] = "train"
    for group in groups[train_cutoff:dev_cutoff]:
        for index in group:
            rows[index]["split"] = "dev"
    for group in groups[dev_cutoff:]:
        for index in group:
            rows[index]["split"] = "test"

    for row in rows:
        if not row.get("split"):
            row["split"] = "unspecified"


def _bounded_ratio(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def split_owner_indices(
    indices: Sequence[int],
    rng: random.Random,
    split_mode: str = "train-test",
    test_ratio: float = 0.2,
    dev_ratio: float = 0.1,
) -> Dict[str, List[int]]:
    shuffled = list(indices)
    rng.shuffle(shuffled)
    count = len(shuffled)
    if count == 0:
        return {"train": [], "dev": [], "test": []}

    bounded_test_ratio = _bounded_ratio(test_ratio)
    bounded_dev_ratio = _bounded_ratio(dev_ratio)

    if split_mode == "train-test":
        if count == 1:
            return {"train": shuffled, "dev": [], "test": []}
        num_test = max(1, int(round(count * bounded_test_ratio)))
        num_test = min(num_test, count - 1)
        num_train = count - num_test
        return {
            "train": shuffled[:num_train],
            "dev": [],
            "test": shuffled[num_train:],
        }

    if count == 1:
        return {"train": shuffled, "dev": [], "test": []}
    if count == 2:
        return {"train": shuffled[:1], "dev": [], "test": shuffled[1:]}
    if count < 10:
        return {
            "train": shuffled[:-2],
            "dev": shuffled[-2:-1],
            "test": shuffled[-1:],
        }

    num_dev = max(1, int(round(count * bounded_dev_ratio)))
    num_test = max(1, int(round(count * bounded_test_ratio)))
    if num_dev + num_test >= count:
        overflow = num_dev + num_test - (count - 1)
        while overflow > 0 and (num_test > 1 or num_dev > 1):
            if num_test >= num_dev and num_test > 1:
                num_test -= 1
            elif num_dev > 1:
                num_dev -= 1
            overflow -= 1
        if num_dev + num_test >= count:
            num_dev = 1
            num_test = 1

    num_train = count - num_dev - num_test
    return {
        "train": shuffled[:num_train],
        "dev": shuffled[num_train : num_train + num_dev],
        "test": shuffled[num_train + num_dev :],
    }


def assign_owner_based_splits(
    rows: Sequence[Dict[str, object]],
    seed: int,
    split_mode: str = "train-test",
    test_ratio: float = 0.2,
    dev_ratio: float = 0.1,
) -> None:
    owner_to_indices: Dict[str, List[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        owner_name = str(row.get("owner_name") or "").strip()
        owner_key = owner_name or f"__missing_owner__::{index}"
        owner_to_indices[owner_key].append(index)

    rng = random.Random(seed)
    for indices in owner_to_indices.values():
        split_indices = split_owner_indices(
            indices=indices,
            rng=rng,
            split_mode=split_mode,
            test_ratio=test_ratio,
            dev_ratio=dev_ratio,
        )
        for split_name, split_members in split_indices.items():
            for index in split_members:
                rows[index]["split"] = split_name

    for row in rows:
        if not row.get("split"):
            row["split"] = "unspecified"


def shuffle_rows_for_output(
    rows: Sequence[Dict[str, object]],
    seed: int,
) -> List[Dict[str, object]]:
    by_split: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_split[str(row.get("split") or "unspecified")].append(row)

    rng = random.Random(seed)
    ordered_rows: List[Dict[str, object]] = []
    split_order = ("train", "dev", "test", "unspecified")
    seen_splits = set()

    for split_name in split_order:
        split_rows = list(by_split.get(split_name, ()))
        if not split_rows:
            continue
        rng.shuffle(split_rows)
        ordered_rows.extend(split_rows)
        seen_splits.add(split_name)

    for split_name in sorted(split for split in by_split.keys() if split not in seen_splits):
        split_rows = list(by_split.get(split_name, ()))
        rng.shuffle(split_rows)
        ordered_rows.extend(split_rows)

    return ordered_rows


def compute_domain_overlap(rows: Sequence[Dict[str, object]], left_split: str, right_split: str) -> int:
    left_domains = {
        str(row.get("domain") or "").strip()
        for row in rows
        if str(row.get("split") or "").strip() == left_split and str(row.get("domain") or "").strip()
    }
    right_domains = {
        str(row.get("domain") or "").strip()
        for row in rows
        if str(row.get("split") or "").strip() == right_split and str(row.get("domain") or "").strip()
    }
    return len(left_domains & right_domains)


def compute_owner_overlap(rows: Sequence[Dict[str, object]], left_split: str, right_split: str) -> int:
    left_owners = {
        str(row.get("owner_name") or "").strip()
        for row in rows
        if str(row.get("split") or "").strip() == left_split and str(row.get("owner_name") or "").strip()
    }
    right_owners = {
        str(row.get("owner_name") or "").strip()
        for row in rows
        if str(row.get("split") or "").strip() == right_split and str(row.get("owner_name") or "").strip()
    }
    return len(left_owners & right_owners)


def normalize_owner_name(raw_row: Dict[str, str]) -> Optional[str]:
    for field in ("org", "owner_name", "owner", "organization", "org_name"):
        value = str(raw_row.get(field) or "").strip()
        if value:
            return value
    return None


def normalize_row(
    raw_row: Dict[str, str],
    asndb,
) -> Dict[str, object]:
    ip = str(raw_row.get("ip") or "").strip() or None
    raw_domain = str(raw_row.get("domain") or "").strip() or None
    fallback_asn = str(raw_row.get("asn") or "").strip() or None
    owner_name = normalize_owner_name(raw_row)
    network_metadata = lookup_ip_metadata(asndb, ip, fallback_asn=fallback_asn)

    return {
        "website_id": ip or str(raw_row.get("id") or "").strip() or "",
        "url": ip or "",
        "ip": ip or "",
        "domain": normalize_domain_value(raw_domain) or "",
        "raw_domain": raw_domain or "",
        "asn": network_metadata["asn"] or "",
        "bgp_prefix": network_metadata["bgp_prefix"] or "",
        "c_block": network_metadata["c_block"] or "",
        "owner_name": owner_name or "",
        "split": "",
        "source_file": str(raw_row.get("__source_file") or ""),
    }


def row_richness_score(row: Dict[str, object]) -> Tuple[int, int, int, int, int]:
    return (
        1 if str(row.get("owner_name") or "").strip() else 0,
        1 if str(row.get("domain") or "").strip() else 0,
        1 if str(row.get("asn") or "").strip() else 0,
        1 if str(row.get("bgp_prefix") or "").strip() else 0,
        1 if str(row.get("c_block") or "").strip() else 0,
    )


def merge_duplicate_rows(
    existing: Dict[str, object],
    incoming: Dict[str, object],
    strategy: str,
) -> Dict[str, object]:
    if strategy == "prefer-first":
        base = dict(existing)
        other = incoming
    elif strategy == "prefer-last":
        base = dict(incoming)
        other = existing
    else:
        if row_richness_score(incoming) > row_richness_score(existing):
            base = dict(incoming)
            other = existing
        else:
            base = dict(existing)
            other = incoming

    for key, value in other.items():
        if key == "source_file":
            continue
        if not str(base.get(key) or "").strip() and str(value or "").strip():
            base[key] = value

    source_files = [
        item
        for item in (
            str(existing.get("source_file") or "").strip(),
            str(incoming.get("source_file") or "").strip(),
        )
        if item
    ]
    if source_files:
        base["source_file"] = ";".join(dict.fromkeys(source_files))

    return base


def dedupe_prepared_rows(
    rows: Sequence[Dict[str, object]],
    strategy: str,
) -> Tuple[List[Dict[str, object]], Dict[str, int]]:
    merged_by_ip: Dict[str, Dict[str, object]] = {}
    duplicate_rows = 0

    for row in rows:
        key = str(row.get("website_id") or row.get("ip") or "").strip()
        if not key:
            continue
        if key not in merged_by_ip:
            merged_by_ip[key] = dict(row)
            continue
        duplicate_rows += 1
        merged_by_ip[key] = merge_duplicate_rows(merged_by_ip[key], row, strategy)

    deduped_rows = list(merged_by_ip.values())
    dedupe_stats = {
        "before": len(rows),
        "after": len(deduped_rows),
        "duplicate_rows": duplicate_rows,
    }
    return deduped_rows, dedupe_stats


def owner_diversity_key(row: Dict[str, object]) -> str:
    for field in ("domain", "bgp_prefix", "asn", "c_block", "ip"):
        value = str(row.get(field) or "").strip()
        if value:
            return f"{field}::{value}"
    return "unknown"


def sample_rows_per_owner(
    rows: Sequence[Dict[str, object]],
    max_records_per_owner: Optional[int],
    seed: int,
) -> Tuple[List[Dict[str, object]], Dict[str, int]]:
    if not max_records_per_owner or max_records_per_owner <= 0:
        return list(rows), {"owners_trimmed": 0, "rows_removed": 0}

    owner_groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for index, row in enumerate(rows):
        owner_name = str(row.get("owner_name") or "").strip()
        owner_key = owner_name or f"__missing_owner__::{index}"
        owner_groups[owner_key].append(dict(row))

    rng = random.Random(seed)
    sampled_rows: List[Dict[str, object]] = []
    owners_trimmed = 0
    rows_removed = 0

    for owner_key, owner_rows in owner_groups.items():
        if len(owner_rows) <= max_records_per_owner:
            sampled_rows.extend(owner_rows)
            continue

        owners_trimmed += 1
        rows_removed += len(owner_rows) - max_records_per_owner

        buckets: Dict[str, List[Dict[str, object]]] = defaultdict(list)
        for row in owner_rows:
            buckets[owner_diversity_key(row)].append(dict(row))

        bucket_rows = list(buckets.values())
        for items in bucket_rows:
            rng.shuffle(items)
        rng.shuffle(bucket_rows)

        selected: List[Dict[str, object]] = []
        progressed = True
        while len(selected) < max_records_per_owner and progressed:
            progressed = False
            for items in bucket_rows:
                if items and len(selected) < max_records_per_owner:
                    selected.append(items.pop())
                    progressed = True

        if len(selected) < max_records_per_owner:
            leftovers = [row for items in bucket_rows for row in items]
            rng.shuffle(leftovers)
            selected.extend(leftovers[: max_records_per_owner - len(selected)])

        sampled_rows.extend(selected)

    return sampled_rows, {
        "owners_trimmed": owners_trimmed,
        "rows_removed": rows_removed,
    }


def write_csv_rows(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "website_id",
        "url",
        "ip",
        "domain",
        "raw_domain",
        "asn",
        "bgp_prefix",
        "c_block",
        "owner_name",
        "split",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def print_summary(
    rows: Sequence[Dict[str, object]],
    split_strategy: str,
    input_paths: Sequence[Path],
    source_counts: Dict[str, int],
    ip_version_stats: Dict[str, int],
    dedupe_stats: Dict[str, int],
    sampling_stats: Dict[str, int],
) -> None:
    split_counts = Counter(str(row.get("split") or "unspecified") for row in rows)
    labeled_count = sum(1 for row in rows if str(row.get("owner_name") or "").strip())
    domain_count = sum(1 for row in rows if str(row.get("domain") or "").strip())
    prefix_count = sum(1 for row in rows if str(row.get("bgp_prefix") or "").strip())
    asn_count = sum(1 for row in rows if str(row.get("asn") or "").strip())
    owner_count = len(
        {
            str(row.get("owner_name") or "").strip()
            for row in rows
            if str(row.get("owner_name") or "").strip()
        }
    )
    ipv4_count = sum(1 for row in rows if parse_ip_version(str(row.get("ip") or "")) == 4)
    ipv6_count = sum(1 for row in rows if parse_ip_version(str(row.get("ip") or "")) == 6)
    train_test_domain_overlap = compute_domain_overlap(rows, "train", "test")
    train_dev_domain_overlap = compute_domain_overlap(rows, "train", "dev")
    dev_test_domain_overlap = compute_domain_overlap(rows, "dev", "test")
    train_test_owner_overlap = compute_owner_overlap(rows, "train", "test")
    train_dev_owner_overlap = compute_owner_overlap(rows, "train", "dev")
    dev_test_owner_overlap = compute_owner_overlap(rows, "dev", "test")

    print("[Prepared Dataset Summary]")
    print(f"Input files: {[path.name for path in input_paths]}")
    print(f"Source row counts: {dict(sorted(source_counts.items()))}")
    print(f"Records after IP-version filter: kept={ip_version_stats['kept']} dropped={ip_version_stats['dropped']}")
    print(
        "Deduplication: "
        f"before={dedupe_stats['before']} after={dedupe_stats['after']} duplicates_merged={dedupe_stats['duplicate_rows']}"
    )
    print(
        "Owner sampling: "
        f"owners_trimmed={sampling_stats['owners_trimmed']} rows_removed={sampling_stats['rows_removed']}"
    )
    print(f"Records: {len(rows)}")
    print(f"Labeled records: {labeled_count}")
    print(f"Unique owners: {owner_count}")
    print(f"Split strategy: {split_strategy}")
    print(f"IPv4 records: {ipv4_count}")
    print(f"IPv6 records: {ipv6_count}")
    print(f"Records with normalized primary domain: {domain_count}")
    print(f"Records with ASN: {asn_count}")
    print(f"Records with BGP prefix: {prefix_count}")
    print(f"Split counts: {dict(sorted(split_counts.items()))}")
    print(
        "Owner overlap counts: "
        f"train/dev={train_dev_owner_overlap}, "
        f"train/test={train_test_owner_overlap}, "
        f"dev/test={dev_test_owner_overlap}"
    )
    print(
        "Primary-domain overlap counts: "
        f"train/dev={train_dev_domain_overlap}, "
        f"train/test={train_test_domain_overlap}, "
        f"dev/test={dev_test_domain_overlap}"
    )


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    input_paths = [Path(args.input), *(Path(path) for path in args.merge_inputs)]
    output_path = Path(args.output)
    pyasn_db_path = Path(args.pyasn_db)

    for input_path in input_paths:
        if not input_path.exists():
            raise FileNotFoundError(f"Input TSV file not found: {input_path}")
    if not pyasn_db_path.exists():
        raise FileNotFoundError(f"pyasn database file not found: {pyasn_db_path}")

    pyasn = load_local_pyasn()
    asndb = pyasn.pyasn(str(pyasn_db_path))

    raw_rows, source_counts = load_tsv_rows(input_paths, limit=args.limit)
    filtered_raw_rows, ip_version_stats = filter_rows_by_ip_version(raw_rows, ip_version=args.ip_version)
    prepared_rows = [normalize_row(raw_row, asndb) for raw_row in filtered_raw_rows]
    prepared_rows, dedupe_stats = dedupe_prepared_rows(prepared_rows, strategy=args.dedupe_strategy)
    prepared_rows, sampling_stats = sample_rows_per_owner(
        prepared_rows,
        max_records_per_owner=args.max_records_per_owner,
        seed=args.seed,
    )

    if args.split_strategy == "owner":
        assign_owner_based_splits(
            prepared_rows,
            seed=args.seed,
            split_mode=args.split_mode,
            test_ratio=args.test_ratio,
            dev_ratio=args.dev_ratio,
        )
    else:
        assign_group_based_splits(
            prepared_rows,
            seed=args.seed,
            split_mode=args.split_mode,
            test_ratio=args.test_ratio,
            dev_ratio=args.dev_ratio,
        )

    output_rows = list(prepared_rows)
    if args.shuffle_output_rows:
        output_rows = shuffle_rows_for_output(
            output_rows,
            seed=args.output_order_seed if args.output_order_seed is not None else args.seed,
        )

    write_csv_rows(output_path, output_rows)
    print_summary(
        output_rows,
        split_strategy=args.split_strategy,
        input_paths=input_paths,
        source_counts=source_counts,
        ip_version_stats=ip_version_stats,
        dedupe_stats=dedupe_stats,
        sampling_stats=sampling_stats,
    )
    print(f"[Output File] {output_path}")


if __name__ == "__main__":
    main()
