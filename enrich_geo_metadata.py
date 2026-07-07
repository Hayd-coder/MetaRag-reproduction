from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional


REPO_ROOT = Path(__file__).resolve().parent
SEARCH_ROOT = REPO_ROOT / "search" / "search"
DEFAULT_CHANNEL = "[2001:da8:ff:212::12:8]:50051"


@dataclass
class GeoLookupResult:
    ip: str
    lat: str = ""
    lon: str = ""
    continent: str = ""
    country: str = ""
    city: str = ""
    raw_result: str = ""
    comment: str = ""
    geo_status: str = "not_processed"
    geo_error: str = ""


def load_proto_modules():
    if not SEARCH_ROOT.exists():
        raise FileNotFoundError(f"Search client directory not found: {SEARCH_ROOT}")

    sys.path.insert(0, str(SEARCH_ROOT))
    try:
        import protos.hello_pb2  # type: ignore
        from protos.hello_pb2_grpc import HelloStub  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Failed to import generated protobuf modules from `search/search/protos`. "
            "This usually means your installed `protobuf` version is incompatible with "
            "`hello_pb2.py`. The current generated file expects protobuf 5.28.1 or newer."
        ) from exc

    return protos.hello_pb2, HelloStub


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV file has no header row: {path}")
        return list(reader)


def write_csv_rows(path: Path, fieldnames: Iterable[str], rows: Iterable[Dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def extract_unique_ips(rows: List[Dict[str, str]], ip_column: str) -> List[str]:
    seen = set()
    unique_ips: List[str] = []
    for row in rows:
        ip = (row.get(ip_column) or "").strip()
        if not ip or ip in seen:
            continue
        seen.add(ip)
        unique_ips.append(ip)
    return unique_ips


def read_geo_cache(path: Path) -> Dict[str, GeoLookupResult]:
    if not path.exists():
        return {}

    rows = read_csv_rows(path)
    results: Dict[str, GeoLookupResult] = {}
    for row in rows:
        ip = (row.get("ip") or "").strip()
        if not ip:
            continue
        results[ip] = GeoLookupResult(
            ip=ip,
            lat=row.get("lat", ""),
            lon=row.get("lon", ""),
            continent=row.get("continent", ""),
            country=row.get("country", ""),
            city=row.get("city", ""),
            raw_result=row.get("raw_result", ""),
            comment=row.get("comment", ""),
            geo_status=row.get("geo_status", "not_processed"),
            geo_error=row.get("geo_error", ""),
        )
    return results


def write_geo_cache(path: Path, results: Dict[str, GeoLookupResult]) -> None:
    fieldnames = [
        "ip",
        "lat",
        "lon",
        "continent",
        "country",
        "city",
        "raw_result",
        "comment",
        "geo_status",
        "geo_error",
    ]
    rows = []
    for ip in sorted(results):
        result = results[ip]
        rows.append(
            {
                "ip": result.ip,
                "lat": result.lat,
                "lon": result.lon,
                "continent": result.continent,
                "country": result.country,
                "city": result.city,
                "raw_result": result.raw_result,
                "comment": result.comment,
                "geo_status": result.geo_status,
                "geo_error": result.geo_error,
            }
        )
    write_csv_rows(path, fieldnames, rows)


def query_batch(
    ip_batch: List[str],
    channel_target: str,
    timeout_seconds: float,
) -> Dict[str, GeoLookupResult]:
    try:
        import grpc
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing dependency `grpcio`. Install it first with `pip install grpcio`."
        ) from exc

    hello_pb2, HelloStub = load_proto_modules()
    results = {
        ip: GeoLookupResult(ip=ip, geo_status="no_response", geo_error="No response entry returned")
        for ip in ip_batch
    }

    with grpc.insecure_channel(channel_target) as channel:
        stub = HelloStub(channel)
        request = hello_pb2.queryIP(ipList=ip_batch)
        response = stub.query(request, timeout=timeout_seconds)
        for item in response.geoInfo:
            ip = getattr(item, "ip", "")
            if not ip:
                continue
            results[ip] = GeoLookupResult(
                ip=ip,
                lat=str(getattr(item, "lat", "") or ""),
                lon=str(getattr(item, "lon", "") or ""),
                continent=str(getattr(item, "continent", "") or ""),
                country=str(getattr(item, "country", "") or ""),
                city=str(getattr(item, "city", "") or ""),
                raw_result=str(getattr(item, "rawResult", "") or ""),
                comment=str(getattr(item, "comment", "") or ""),
                geo_status="ok",
                geo_error="",
            )

    return results


def merge_geo_into_rows(
    input_rows: List[Dict[str, str]],
    lookup_results: Dict[str, GeoLookupResult],
    ip_column: str,
) -> List[Dict[str, object]]:
    merged_rows: List[Dict[str, object]] = []
    for row in input_rows:
        ip = (row.get(ip_column) or "").strip()
        result = lookup_results.get(ip)
        merged_row = dict(row)
        merged_row["geo_lat"] = result.lat if result else ""
        merged_row["geo_lon"] = result.lon if result else ""
        merged_row["geo_continent"] = result.continent if result else ""
        merged_row["geo_country"] = result.country if result else ""
        merged_row["geo_city"] = result.city if result else ""
        merged_row["geo_raw_result"] = result.raw_result if result else ""
        merged_row["geo_comment"] = result.comment if result else ""
        merged_row["geo_status"] = result.geo_status if result else ("missing_ip" if not ip else "not_processed")
        merged_row["geo_error"] = result.geo_error if result else ("" if ip else "No IP available")
        merged_rows.append(merged_row)
    return merged_rows


def enrich_geo(
    input_path: Path,
    output_path: Path,
    cache_path: Path,
    ip_column: str,
    channel_target: str,
    batch_size: int,
    progress_every: int,
    timeout_seconds: float,
    resume: bool,
) -> None:
    # Fail fast before starting the long-running loop.
    load_proto_modules()

    input_rows = read_csv_rows(input_path)
    unique_ips = extract_unique_ips(input_rows, ip_column)
    existing_results = read_geo_cache(cache_path) if resume else {}
    reusable_results = {
        ip: result for ip, result in existing_results.items() if result.geo_status == "ok"
    }

    pending_ips = [ip for ip in unique_ips if ip not in reusable_results]

    print(f"Input rows: {len(input_rows)}", flush=True)
    print(f"Unique resolved IPs: {len(unique_ips)}", flush=True)
    print(f"Reusable cached IPs: {len(reusable_results)}", flush=True)
    print(f"Pending IPs: {len(pending_ips)}", flush=True)
    print(f"Channel target: {channel_target}", flush=True)

    interrupted = False
    processed = 0
    batch_counter = 0
    lookup_results = dict(reusable_results)

    try:
        for start in range(0, len(pending_ips), batch_size):
            batch = pending_ips[start:start + batch_size]
            batch_counter += 1
            try:
                batch_results = query_batch(
                    ip_batch=batch,
                    channel_target=channel_target,
                    timeout_seconds=timeout_seconds,
                )
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                batch_results = {
                    ip: GeoLookupResult(
                        ip=ip,
                        geo_status="query_failed",
                        geo_error=f"{type(exc).__name__}: {exc}",
                    )
                    for ip in batch
                }

            lookup_results.update(batch_results)
            processed += len(batch)
            write_geo_cache(cache_path, lookup_results)

            if (
                batch_counter == 1
                or batch_counter % progress_every == 0
                or processed == len(pending_ips)
            ):
                ok_count = sum(1 for item in lookup_results.values() if item.geo_status == "ok")
                failed_count = sum(
                    1
                    for item in lookup_results.values()
                    if item.geo_status in {"query_failed", "no_response"}
                )
                print(
                    "[Geo Progress] "
                    f"ips={processed}/{len(pending_ips)} "
                    f"cached_total={len(lookup_results)} "
                    f"ok={ok_count} failed={failed_count}",
                    flush=True,
                )
    except KeyboardInterrupt:
        interrupted = True
        print("\nGeo lookup interrupted. Saving partial cache and merged output...", flush=True)
        write_geo_cache(cache_path, lookup_results)

    merged_rows = merge_geo_into_rows(input_rows, lookup_results, ip_column)
    fieldnames = list(merged_rows[0].keys()) if merged_rows else []
    write_csv_rows(output_path, fieldnames, merged_rows)

    ok_rows = sum(1 for row in merged_rows if row["geo_status"] == "ok")
    print(f"Rows with geo data: {ok_rows}", flush=True)
    if interrupted:
        print("Run status: interrupted, partial output saved", flush=True)
    else:
        print("Run status: completed", flush=True)
    print(f"Geo cache file: {cache_path}", flush=True)
    print(f"Merged output file: {output_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query the MetaRAG geo gRPC service and merge geo fields into the enriched domain CSV."
    )
    parser.add_argument(
        "--input",
        default="data/domain_enriched.csv",
        help="Input CSV file containing resolved_ip. Defaults to data/domain_enriched.csv",
    )
    parser.add_argument(
        "--output",
        default="data/domain_enriched_geo.csv",
        help="Output CSV file with appended geo_* columns.",
    )
    parser.add_argument(
        "--cache-output",
        default="data/ip_geo_cache.csv",
        help="Per-IP geo lookup cache CSV. This is also used for resume.",
    )
    parser.add_argument(
        "--ip-column",
        default="resolved_ip",
        help="IP column name in the input CSV.",
    )
    parser.add_argument(
        "--channel",
        default=DEFAULT_CHANNEL,
        help="gRPC channel target for the geo service.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=200,
        help="How many IPs to query in one gRPC batch. Defaults to 200.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1,
        help="Print progress every N batches. Defaults to 1.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=30.0,
        help="Per-batch gRPC timeout in seconds. Defaults to 30.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable loading and reusing the existing IP geo cache.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    enrich_geo(
        input_path=Path(args.input),
        output_path=Path(args.output),
        cache_path=Path(args.cache_output),
        ip_column=args.ip_column,
        channel_target=args.channel,
        batch_size=max(1, args.batch_size),
        progress_every=max(1, args.progress_every),
        timeout_seconds=max(1.0, args.timeout_seconds),
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
