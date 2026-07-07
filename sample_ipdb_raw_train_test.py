from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

from enrich_network_metadata import load_local_pyasn
from prepare_ip_org_dataset import (
    DEFAULT_INPUT,
    DEFAULT_PYASN_DB,
    dedupe_prepared_rows,
    filter_rows_by_ip_version,
    normalize_row,
    owner_diversity_key,
    read_tsv_rows,
)


OUTPUT_FIELDS = [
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


def print_safe(value: object) -> None:
    text = str(value)
    try:
        print(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        sys.stdout.buffer.write((text + "\n").encode(encoding, errors="replace"))
        sys.stdout.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a MetaRAG-ready IPDB train/test subset directly from raw ipdb.tsv. "
            "Rows are sampled by owner after shuffling, then each owner group is split "
            "internally into train/test."
        )
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Raw IPDB TSV path. Expected columns include ip, domain, asn, org.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output MetaRAG-ready CSV path.",
    )
    parser.add_argument(
        "--pyasn-db",
        default=str(DEFAULT_PYASN_DB),
        help="pyasn .dat file used to fill BGP prefix / C-block metadata.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=1000,
        help="Target total rows after owner-balanced sampling.",
    )
    parser.add_argument(
        "--rows-per-owner",
        type=int,
        default=10,
        help="Preferred rows sampled per owner. With 10 and --test-ratio 0.2, each owner contributes 8 train + 2 test.",
    )
    parser.add_argument(
        "--min-owner-size",
        type=int,
        default=10,
        help="Only sample owners with at least this many deduplicated rows.",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="Test ratio inside each sampled owner group.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for owner sampling, row sampling, and split assignment.",
    )
    parser.add_argument(
        "--ip-version",
        choices=("all", "ipv4", "ipv6"),
        default="all",
        help="Optionally filter raw IPDB rows before sampling.",
    )
    parser.add_argument(
        "--shuffle-output",
        action="store_true",
        help="Shuffle final output rows instead of writing train rows followed by test rows.",
    )
    return parser.parse_args()


def write_csv_rows(path: Path, rows: Sequence[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in OUTPUT_FIELDS})


def group_by_owner(rows: Sequence[dict[str, object]]) -> dict[str, list[dict[str, object]]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        owner = str(row.get("owner_name") or "").strip()
        if owner:
            groups[owner].append(dict(row))
    return groups


def sample_diverse_owner_rows(
    owner_rows: Sequence[dict[str, object]],
    take_count: int,
    rng: random.Random,
) -> list[dict[str, object]]:
    buckets: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in owner_rows:
        buckets[owner_diversity_key(row)].append(dict(row))

    bucket_rows = list(buckets.values())
    for bucket in bucket_rows:
        rng.shuffle(bucket)
    rng.shuffle(bucket_rows)

    selected: list[dict[str, object]] = []
    progressed = True
    while len(selected) < take_count and progressed:
        progressed = False
        for bucket in bucket_rows:
            if bucket and len(selected) < take_count:
                selected.append(bucket.pop())
                progressed = True

    if len(selected) < take_count:
        leftovers = [row for bucket in bucket_rows for row in bucket]
        rng.shuffle(leftovers)
        selected.extend(leftovers[: take_count - len(selected)])

    return selected


def sample_owner_groups(
    owner_groups: dict[str, list[dict[str, object]]],
    max_rows: int,
    rows_per_owner: int,
    min_owner_size: int,
    seed: int,
) -> dict[str, list[dict[str, object]]]:
    rng = random.Random(seed)
    eligible_owners = [
        owner for owner, rows in owner_groups.items() if len(rows) >= min_owner_size
    ]
    rng.shuffle(eligible_owners)

    sampled: dict[str, list[dict[str, object]]] = {}
    remaining = max(0, max_rows)
    per_owner = max(1, rows_per_owner)

    for owner in eligible_owners:
        if remaining <= 0:
            break
        take_count = min(per_owner, remaining, len(owner_groups[owner]))
        if take_count <= 0:
            continue
        sampled[owner] = sample_diverse_owner_rows(owner_groups[owner], take_count, rng)
        remaining -= take_count

    return sampled


def split_owner_rows_train_test(
    owner_rows: Sequence[dict[str, object]],
    test_ratio: float,
    rng: random.Random,
) -> list[dict[str, object]]:
    rows = [dict(row) for row in owner_rows]
    rng.shuffle(rows)
    count = len(rows)

    if count <= 1:
        for row in rows:
            row["split"] = "train"
        return rows

    bounded_test_ratio = max(0.0, min(1.0, float(test_ratio)))
    num_test = max(1, int(round(count * bounded_test_ratio)))
    num_test = min(num_test, count - 1)
    num_train = count - num_test

    for row in rows[:num_train]:
        row["split"] = "train"
    for row in rows[num_train:]:
        row["split"] = "test"
    return rows


def order_rows(
    rows: Sequence[dict[str, object]],
    rng: random.Random,
    shuffle_output: bool,
) -> list[dict[str, object]]:
    output_rows = [dict(row) for row in rows]
    if shuffle_output:
        rng.shuffle(output_rows)
        return output_rows

    by_split: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in output_rows:
        by_split[str(row.get("split") or "unspecified")].append(row)

    ordered: list[dict[str, object]] = []
    for split in ("train", "test", "unspecified"):
        split_rows = list(by_split.get(split, ()))
        rng.shuffle(split_rows)
        ordered.extend(split_rows)
    return ordered


def summarize(rows: Sequence[dict[str, object]], owner_group_count: int) -> None:
    split_counts = Counter(str(row.get("split") or "") for row in rows)
    owner_counts = Counter(str(row.get("owner_name") or "").strip() for row in rows)
    train_owners = {
        str(row.get("owner_name") or "").strip()
        for row in rows
        if str(row.get("split") or "") == "train"
    }
    test_owners = {
        str(row.get("owner_name") or "").strip()
        for row in rows
        if str(row.get("split") or "") == "test"
    }
    print_safe(f"eligible_owners = {owner_group_count}")
    print_safe(f"output_rows = {len(rows)}")
    print_safe(f"selected_owners = {len(owner_counts)}")
    print_safe(f"split_counts = {dict(sorted(split_counts.items()))}")
    print_safe(f"train_test_owner_overlap = {len(train_owners & test_owners)}")
    print_safe(f"max_owner_frequency = {max(owner_counts.values()) if owner_counts else 0}")
    print_safe(f"min_owner_frequency = {min(owner_counts.values()) if owner_counts else 0}")
    print_safe(f"top_10_owners = {owner_counts.most_common(10)}")


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    pyasn_db_path = Path(args.pyasn_db)

    if not input_path.exists():
        raise FileNotFoundError(f"Raw IPDB input not found: {input_path}")
    if not pyasn_db_path.exists():
        raise FileNotFoundError(f"pyasn database not found: {pyasn_db_path}")

    raw_rows = read_tsv_rows(input_path)
    filtered_raw_rows, ip_version_stats = filter_rows_by_ip_version(
        raw_rows,
        ip_version=args.ip_version,
    )

    pyasn = load_local_pyasn()
    asndb = pyasn.pyasn(str(pyasn_db_path))
    prepared_rows = [normalize_row(raw_row, asndb) for raw_row in filtered_raw_rows]
    prepared_rows, dedupe_stats = dedupe_prepared_rows(
        prepared_rows,
        strategy="prefer-richer",
    )

    owner_groups = group_by_owner(prepared_rows)
    eligible_owner_count = sum(
        1 for rows in owner_groups.values() if len(rows) >= args.min_owner_size
    )
    sampled_groups = sample_owner_groups(
        owner_groups=owner_groups,
        max_rows=args.max_rows,
        rows_per_owner=args.rows_per_owner,
        min_owner_size=args.min_owner_size,
        seed=args.seed,
    )

    split_rng = random.Random(args.seed + 1)
    split_rows: list[dict[str, object]] = []
    for owner_rows in sampled_groups.values():
        split_rows.extend(
            split_owner_rows_train_test(
                owner_rows=owner_rows,
                test_ratio=args.test_ratio,
                rng=split_rng,
            )
        )

    output_rows = order_rows(split_rows, split_rng, shuffle_output=args.shuffle_output)
    write_csv_rows(output_path, output_rows)

    print_safe(f"input = {input_path}")
    print_safe(f"output = {output_path}")
    print_safe(f"pyasn_db = {pyasn_db_path}")
    print_safe(f"seed = {args.seed}")
    print_safe(f"raw_rows = {len(raw_rows)}")
    print_safe(
        "ip_version_filter = "
        f"kept={ip_version_stats['kept']} dropped={ip_version_stats['dropped']}"
    )
    print_safe(
        "dedupe = "
        f"before={dedupe_stats['before']} after={dedupe_stats['after']} "
        f"duplicates_merged={dedupe_stats['duplicate_rows']}"
    )
    print_safe(f"requested_rows = {args.max_rows}")
    print_safe(f"rows_per_owner = {args.rows_per_owner}")
    print_safe(f"min_owner_size = {args.min_owner_size}")
    print_safe(f"test_ratio = {args.test_ratio}")
    summarize(output_rows, owner_group_count=eligible_owner_count)


if __name__ == "__main__":
    main()
