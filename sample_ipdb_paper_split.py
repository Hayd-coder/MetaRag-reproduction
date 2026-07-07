from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path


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
            "Build an owner-balanced IPDB subset from a MetaRAG-ready CSV, then split "
            "each sampled owner group into train/test or train/val/test."
        )
    )
    parser.add_argument(
        "--input",
        default=str(Path("data") / "ipdb_metarag_ready_cap1000.csv"),
        help="Prepared IPDB CSV input.",
    )
    parser.add_argument("--output", required=True, help="Output CSV path.")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=1000,
        help="Target total number of rows in the output dataset.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--rows-per-owner",
        type=int,
        default=10,
        help=(
            "Preferred number of rows per selected owner. With 10 and train-test "
            "test-ratio 0.2, each owner contributes 8 train + 2 test."
        ),
    )
    parser.add_argument(
        "--split-mode",
        choices=("train-test", "train-val-test"),
        default="train-val-test",
        help="Whether to create only train/test or paper-style train/val/test splits.",
    )
    parser.add_argument(
        "--min-owner-size",
        type=int,
        default=10,
        help="Only sample owners with at least this many rows.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Train split ratio for owners with at least 10 sampled rows.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Validation split ratio for owners with at least 10 sampled rows.",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
        help="Test split ratio for owners with at least 10 sampled rows.",
    )
    parser.add_argument(
        "--shuffle-output",
        action="store_true",
        help="Shuffle the final output rows instead of writing train/val/test blocks.",
    )
    return parser.parse_args()


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    if "split" not in fieldnames:
        fieldnames = [*fieldnames, "split"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def group_rows_by_owner(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        owner = str(row.get("owner_name") or "").strip()
        if owner:
            groups[owner].append(row)
    return groups


def sample_owner_groups(
    owner_groups: dict[str, list[dict[str, str]]],
    max_rows: int,
    rows_per_owner: int,
    min_owner_size: int,
    seed: int,
) -> dict[str, list[dict[str, str]]]:
    rng = random.Random(seed)
    eligible_owners = [
        owner for owner, rows in owner_groups.items() if len(rows) >= min_owner_size
    ]
    rng.shuffle(eligible_owners)
    sampled: dict[str, list[dict[str, str]]] = {}
    remaining = max(max_rows, 0)
    per_owner = max(rows_per_owner, 1)

    for owner in eligible_owners:
        if remaining <= 0:
            break
        take_count = min(per_owner, remaining, len(owner_groups[owner]))
        if take_count <= 0:
            continue
        owner_rows = list(owner_groups[owner])
        rng.shuffle(owner_rows)
        sampled[owner] = owner_rows[:take_count]
        remaining -= take_count

    return sampled


def split_owner_rows(
    owner_rows: list[dict[str, str]],
    rng: random.Random,
    split_mode: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> list[dict[str, str]]:
    rows = [dict(row) for row in owner_rows]
    rng.shuffle(rows)
    count = len(rows)

    if count < 3:
        for row in rows:
            row["split"] = "train"
        return rows

    if split_mode == "train-test":
        bounded_test_ratio = max(0.0, min(1.0, float(test_ratio)))
        num_test = max(1, int(round(count * bounded_test_ratio)))
        num_test = min(num_test, count - 1)
        num_train = count - num_test

        for row in rows[:num_train]:
            row["split"] = "train"
        for row in rows[num_train:]:
            row["split"] = "test"
        return rows

    if count < 10:
        num_val = 1
        num_test = 1
        num_train = count - num_val - num_test
    else:
        ratio_total = train_ratio + val_ratio + test_ratio
        if ratio_total <= 0:
            train_ratio, val_ratio, test_ratio = 0.8, 0.1, 0.1
            ratio_total = 1.0
        normalized_train = train_ratio / ratio_total
        normalized_val = val_ratio / ratio_total
        normalized_test = test_ratio / ratio_total
        num_val = max(1, int(round(count * normalized_val)))
        num_test = max(1, int(round(count * normalized_test)))
        if num_val + num_test >= count:
            overflow = num_val + num_test - (count - 1)
            while overflow > 0 and (num_val > 1 or num_test > 1):
                if num_test >= num_val and num_test > 1:
                    num_test -= 1
                elif num_val > 1:
                    num_val -= 1
                overflow -= 1
        num_train = count - num_val - num_test
        expected_train = int(math.floor(count * normalized_train))
        if num_train < 1 and expected_train >= 1:
            num_train = 1
            if num_test > num_val and num_test > 1:
                num_test -= 1
            elif num_val > 1:
                num_val -= 1

    for row in rows[:num_train]:
        row["split"] = "train"
    for row in rows[num_train : num_train + num_val]:
        row["split"] = "val"
    for row in rows[num_train + num_val : num_train + num_val + num_test]:
        row["split"] = "test"
    return rows


def order_output_rows(
    rows: list[dict[str, str]],
    rng: random.Random,
    shuffle_output: bool,
) -> list[dict[str, str]]:
    if shuffle_output:
        output_rows = list(rows)
        rng.shuffle(output_rows)
        return output_rows

    by_split: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_split[str(row.get("split") or "unspecified")].append(row)
    ordered: list[dict[str, str]] = []
    for split in ("train", "val", "test", "unspecified"):
        split_rows = list(by_split.get(split, ()))
        rng.shuffle(split_rows)
        ordered.extend(split_rows)
    return ordered


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    fieldnames, rows = read_rows(input_path)
    owner_groups = group_rows_by_owner(rows)
    sampled_groups = sample_owner_groups(
        owner_groups=owner_groups,
        max_rows=args.max_rows,
        rows_per_owner=args.rows_per_owner,
        min_owner_size=args.min_owner_size,
        seed=args.seed,
    )

    rng = random.Random(args.seed + 1)
    split_rows: list[dict[str, str]] = []
    for owner_rows in sampled_groups.values():
        split_rows.extend(
            split_owner_rows(
                owner_rows=owner_rows,
                rng=rng,
                split_mode=args.split_mode,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
            )
        )
    output_rows = order_output_rows(split_rows, rng=rng, shuffle_output=args.shuffle_output)
    write_rows(output_path, fieldnames, output_rows)

    split_counts = Counter(str(row.get("split") or "") for row in output_rows)
    owner_counts = Counter(str(row.get("owner_name") or "").strip() for row in output_rows)
    print_safe(f"input = {input_path}")
    print_safe(f"output = {output_path}")
    print_safe(f"seed = {args.seed}")
    print_safe(f"requested_rows = {args.max_rows}")
    print_safe(f"output_rows = {len(output_rows)}")
    print_safe(f"rows_per_owner = {args.rows_per_owner}")
    print_safe(f"min_owner_size = {args.min_owner_size}")
    print_safe(f"split_mode = {args.split_mode}")
    print_safe(f"selected_owners = {len(owner_counts)}")
    print_safe(f"split_counts = {dict(sorted(split_counts.items()))}")
    print_safe(f"max_owner_frequency = {max(owner_counts.values()) if owner_counts else 0}")
    print_safe(f"top_10_owners = {owner_counts.most_common(10)}")


if __name__ == "__main__":
    main()
