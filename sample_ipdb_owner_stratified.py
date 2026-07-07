from __future__ import annotations

import argparse
import csv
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
        description="Owner-stratified sampling for prepared IPDB CSV files."
    )
    parser.add_argument(
        "--input",
        default=str(Path("data") / "ipdb_metarag_ready_cap1000.csv"),
        help="Prepared IPDB CSV input.",
    )
    parser.add_argument("--output", required=True, help="Output CSV path.")
    parser.add_argument(
        "--splits",
        nargs="*",
        default=["test"],
        help="Splits to sample from. Defaults to test.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=1000,
        help="Target number of sampled rows.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--max-per-owner",
        type=int,
        default=None,
        help=(
            "Optional hard cap per owner. If omitted, the script round-robins owners "
            "until --max-rows is reached."
        ),
    )
    parser.add_argument(
        "--require-owner",
        action="store_true",
        default=True,
        help="Keep only rows with non-empty owner_name before sampling.",
    )
    parser.add_argument(
        "--include-train",
        action="store_true",
        help=(
            "Also include all train rows in the output. Sampled rows keep their original "
            "split, so this produces a MetaRAG-ready train + sampled-test dataset."
        ),
    )
    parser.add_argument(
        "--sampled-test-output",
        default=None,
        help="Optional extra CSV path containing only the sampled rows.",
    )
    return parser.parse_args()


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def filter_rows(
    rows: list[dict[str, str]],
    splits: list[str],
    require_owner: bool,
) -> list[dict[str, str]]:
    wanted_splits = {split.strip().lower() for split in splits if split.strip()}
    filtered = [
        row
        for row in rows
        if not wanted_splits
        or str(row.get("split") or "").strip().lower() in wanted_splits
    ]
    if require_owner:
        filtered = [
            row for row in filtered if str(row.get("owner_name") or "").strip()
        ]
    return filtered


def owner_stratified_sample(
    rows: list[dict[str, str]],
    max_rows: int,
    seed: int,
    max_per_owner: int | None,
) -> list[dict[str, str]]:
    rng = random.Random(seed)
    owner_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        owner = str(row.get("owner_name") or "").strip()
        owner_groups[owner].append(row)

    owners = list(owner_groups)
    rng.shuffle(owners)
    for owner_rows in owner_groups.values():
        rng.shuffle(owner_rows)

    selected: list[dict[str, str]] = []
    selected_counts: Counter[str] = Counter()
    round_index = 0
    while len(selected) < max_rows:
        progressed = False
        for owner in owners:
            if len(selected) >= max_rows:
                break
            if max_per_owner is not None and selected_counts[owner] >= max_per_owner:
                continue
            owner_rows = owner_groups[owner]
            if round_index >= len(owner_rows):
                continue
            selected.append(owner_rows[round_index])
            selected_counts[owner] += 1
            progressed = True
        if not progressed:
            break
        round_index += 1

    rng.shuffle(selected)
    return selected


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    fieldnames, rows = read_rows(input_path)
    filtered_rows = filter_rows(rows, args.splits, args.require_owner)
    selected_rows = owner_stratified_sample(
        filtered_rows,
        max_rows=max(args.max_rows, 0),
        seed=args.seed,
        max_per_owner=args.max_per_owner,
    )
    output_rows = list(selected_rows)
    if args.include_train:
        train_rows = [
            row
            for row in rows
            if str(row.get("split") or "").strip().lower() == "train"
        ]
        output_rows = [*train_rows, *selected_rows]

    write_rows(output_path, fieldnames, output_rows)
    if args.sampled_test_output:
        write_rows(Path(args.sampled_test_output), fieldnames, selected_rows)

    owner_counts = Counter(
        str(row.get("owner_name") or "").strip()
        for row in selected_rows
        if str(row.get("owner_name") or "").strip()
    )
    split_counts = Counter(str(row.get("split") or "") for row in output_rows)
    print_safe(f"input = {input_path}")
    print_safe(f"output = {output_path}")
    if args.sampled_test_output:
        print_safe(f"sampled_test_output = {Path(args.sampled_test_output)}")
    print_safe(f"seed = {args.seed}")
    print_safe(f"requested_rows = {args.max_rows}")
    print_safe(f"selected_sample_rows = {len(selected_rows)}")
    print_safe(f"output_rows = {len(output_rows)}")
    print_safe(f"source_rows_after_filter = {len(filtered_rows)}")
    print_safe(f"split_counts = {dict(sorted(split_counts.items()))}")
    print_safe(f"unique_owners = {len(owner_counts)}")
    print_safe(f"max_owner_frequency = {max(owner_counts.values()) if owner_counts else 0}")
    print_safe(f"owners_with_one_sample = {sum(1 for count in owner_counts.values() if count == 1)}")
    print_safe(f"top_10_owners = {owner_counts.most_common(10)}")


if __name__ == "__main__":
    main()
