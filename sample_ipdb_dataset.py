from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter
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
        description="Shuffle and sample prepared IPDB rows for MetaRAG experiments."
    )
    parser.add_argument(
        "--input",
        default=str(Path("data") / "ipdb_metarag_ready_cap1000.csv"),
        help="Prepared IPDB CSV input.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output CSV path.",
    )
    parser.add_argument(
        "--splits",
        nargs="*",
        default=None,
        help="Optional splits to sample from, for example: --splits test",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Maximum number of rows to output after shuffling. Omit for all rows.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for shuffling.",
    )
    parser.add_argument(
        "--require-owner",
        action="store_true",
        help="Keep only rows with non-empty owner_name before sampling.",
    )
    return parser.parse_args()


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


def write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    fieldnames, rows = read_rows(input_path)

    if args.splits:
        wanted_splits = {split.strip().lower() for split in args.splits if split.strip()}
        rows = [
            row
            for row in rows
            if str(row.get("split") or "").strip().lower() in wanted_splits
        ]

    if args.require_owner:
        rows = [row for row in rows if str(row.get("owner_name") or "").strip()]

    random.Random(args.seed).shuffle(rows)
    if args.max_rows is not None:
        rows = rows[: max(args.max_rows, 0)]

    write_rows(output_path, fieldnames, rows)

    owners = Counter(
        str(row.get("owner_name") or "").strip()
        for row in rows
        if str(row.get("owner_name") or "").strip()
    )
    split_counts = Counter(str(row.get("split") or "") for row in rows)
    print_safe(f"input = {input_path}")
    print_safe(f"output = {output_path}")
    print_safe(f"seed = {args.seed}")
    print_safe(f"rows = {len(rows)}")
    print_safe(f"split_counts = {dict(sorted(split_counts.items()))}")
    print_safe(f"unique_owners = {len(owners)}")
    print_safe(f"max_owner_frequency = {max(owners.values()) if owners else 0}")
    print_safe(f"top_10_owners = {owners.most_common(10)}")


if __name__ == "__main__":
    main()
