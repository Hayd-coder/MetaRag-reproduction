from __future__ import annotations

import argparse
import csv
import socket
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from knowledge_graph import MetaRAGGraph


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_PYASN_DB = REPO_ROOT / "pyasn-master" / "data" / "ipasn_20140513.dat.gz"
LOCAL_PYASN_ROOT = REPO_ROOT / "pyasn-master"


@dataclass
class LookupResult:
    domain: Optional[str]
    ip: Optional[str]
    asn: Optional[int]
    bgp_prefix: Optional[str]
    c_block: Optional[str]
    resolution_status: str
    resolution_error: Optional[str] = None


def load_local_pyasn():
    if LOCAL_PYASN_ROOT.exists():
        sys.path.insert(0, str(LOCAL_PYASN_ROOT))
    try:
        import pyasn  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Failed to import pyasn. Install it with `pip install pyasn`, or place "
            "the original local `pyasn-master` source directory beside this script "
            "and run `python setup.py build_ext --inplace` inside `pyasn-master`."
        ) from exc
    return pyasn


def normalize_domain(domain: Optional[str]) -> Optional[str]:
    if not domain:
        return None
    value = domain.strip().lower()
    if not value:
        return None
    if value.startswith("http://") or value.startswith("https://"):
        value = value.split("://", 1)[1]
    value = value.split("/", 1)[0]
    if ":" in value:
        value = value.split(":", 1)[0]
    return value or None


def resolve_domain_to_ip(domain: str) -> Tuple[Optional[str], Optional[str]]:
    try:
        infos = socket.getaddrinfo(domain, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        return None, f"DNS lookup failed: {exc}"
    except OSError as exc:
        return None, f"Socket error: {exc}"

    ipv4_candidates: List[str] = []
    ipv6_candidates: List[str] = []
    for family, _, _, _, sockaddr in infos:
        if family == socket.AF_INET:
            ipv4_candidates.append(sockaddr[0])
        elif family == socket.AF_INET6:
            ipv6_candidates.append(sockaddr[0])

    if ipv4_candidates:
        return ipv4_candidates[0], None
    if ipv6_candidates:
        return ipv6_candidates[0], None
    return None, "No IP address returned by DNS"


def lookup_domain_metadata(
    domain: Optional[str],
    asndb,
    domain_cache: Dict[str, LookupResult],
) -> LookupResult:
    normalized_domain = normalize_domain(domain)
    if not normalized_domain:
        return LookupResult(
            domain=None,
            ip=None,
            asn=None,
            bgp_prefix=None,
            c_block=None,
            resolution_status="missing_domain",
            resolution_error="Domain is empty",
        )

    if normalized_domain in domain_cache:
        return domain_cache[normalized_domain]

    ip, resolve_error = resolve_domain_to_ip(normalized_domain)
    if not ip:
        result = LookupResult(
            domain=normalized_domain,
            ip=None,
            asn=None,
            bgp_prefix=None,
            c_block=None,
            resolution_status="dns_failed",
            resolution_error=resolve_error,
        )
        domain_cache[normalized_domain] = result
        return result

    asn, bgp_prefix = asndb.lookup(ip)
    result = LookupResult(
        domain=normalized_domain,
        ip=ip,
        asn=asn,
        bgp_prefix=bgp_prefix,
        c_block=MetaRAGGraph.extract_c_block(ip),
        resolution_status="ok",
        resolution_error=resolve_error,
    )
    domain_cache[normalized_domain] = result
    return result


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


def enrich_csv(
    input_path: Path,
    output_path: Path,
    pyasn_db_path: Path,
    id_column: str,
    domain_column: str,
    limit: Optional[int],
    progress_every: int,
) -> None:
    pyasn = load_local_pyasn()
    if not pyasn_db_path.exists():
        raise FileNotFoundError(f"pyasn database file not found: {pyasn_db_path}")
    asndb = pyasn.pyasn(str(pyasn_db_path))

    rows = read_csv_rows(input_path)
    if limit is not None:
        rows = rows[:limit]

    domain_cache: Dict[str, LookupResult] = {}
    normalized_domains_in_order: List[str] = []
    seen_domains = set()
    for row in rows:
        normalized_domain = normalize_domain(row.get(domain_column))
        if not normalized_domain or normalized_domain in seen_domains:
            continue
        seen_domains.add(normalized_domain)
        normalized_domains_in_order.append(normalized_domain)

    print(f"Input rows: {len(rows)}", flush=True)
    print(f"Unique domains: {len(normalized_domains_in_order)}", flush=True)
    print("Starting DNS + pyasn enrichment...", flush=True)

    interrupted = False
    resolved_ok = 0
    dns_failed = 0

    try:
        for index, normalized_domain in enumerate(normalized_domains_in_order, start=1):
            result = lookup_domain_metadata(normalized_domain, asndb, domain_cache)
            if result.resolution_status == "ok":
                resolved_ok += 1
            elif result.resolution_status == "dns_failed":
                dns_failed += 1

            if (
                index == 1
                or index % progress_every == 0
                or index == len(normalized_domains_in_order)
            ):
                print(
                    "[Lookup Progress] "
                    f"domains={index}/{len(normalized_domains_in_order)} "
                    f"ok={resolved_ok} dns_failed={dns_failed}",
                    flush=True,
                )
    except KeyboardInterrupt:
        interrupted = True
        print(
            "\nLookup interrupted. Writing partial results collected so far...",
            flush=True,
        )

    output_rows: List[Dict[str, object]] = []
    for row in rows:
        normalized_domain = normalize_domain(row.get(domain_column))
        if normalized_domain and normalized_domain in domain_cache:
            result = domain_cache[normalized_domain]
        else:
            result = LookupResult(
                domain=normalized_domain,
                ip=None,
                asn=None,
                bgp_prefix=None,
                c_block=None,
                resolution_status="not_processed" if interrupted else "missing_domain",
                resolution_error=(
                    "Lookup interrupted before this domain was processed"
                    if interrupted and normalized_domain
                    else "Domain is empty"
                ),
            )

        enriched_row = dict(row)
        enriched_row["website_id"] = row.get(id_column, "")
        enriched_row["normalized_domain"] = result.domain or ""
        enriched_row["resolved_ip"] = result.ip or ""
        enriched_row["asn"] = result.asn if result.asn is not None else ""
        enriched_row["bgp_prefix"] = result.bgp_prefix or ""
        enriched_row["c_block"] = result.c_block or ""
        enriched_row["resolution_status"] = result.resolution_status
        enriched_row["resolution_error"] = result.resolution_error or ""
        output_rows.append(enriched_row)

    fieldnames: List[str] = list(output_rows[0].keys()) if output_rows else [
        id_column,
        domain_column,
        "website_id",
        "normalized_domain",
        "resolved_ip",
        "asn",
        "bgp_prefix",
        "c_block",
        "resolution_status",
        "resolution_error",
    ]
    write_csv_rows(output_path, fieldnames, output_rows)

    success_count = sum(1 for row in output_rows if row["resolution_status"] == "ok")
    print(f"Resolved rows: {success_count}", flush=True)
    if interrupted:
        print("Run status: interrupted, partial output saved", flush=True)
    else:
        print("Run status: completed", flush=True)
    print(f"Output file: {output_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resolve domains to IPs and enrich them with pyasn metadata."
    )
    parser.add_argument(
        "--input",
        default="data/domain.csv",
        help="Input CSV file. Defaults to data/domain.csv",
    )
    parser.add_argument(
        "--output",
        default="data/domain_enriched.csv",
        help="Output CSV file. Defaults to data/domain_enriched.csv",
    )
    parser.add_argument(
        "--pyasn-db",
        default=str(DEFAULT_PYASN_DB),
        help="Path to the pyasn .dat or .dat.gz database file.",
    )
    parser.add_argument(
        "--id-column",
        default="id",
        help="Column name that stores the website identifier.",
    )
    parser.add_argument(
        "--domain-column",
        default="domain",
        help="Column name that stores the domain name.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional row limit for small dry runs.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Print progress after every N unique domains. Defaults to 100.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    enrich_csv(
        input_path=Path(args.input),
        output_path=Path(args.output),
        pyasn_db_path=Path(args.pyasn_db),
        id_column=args.id_column,
        domain_column=args.domain_column,
        limit=args.limit,
        progress_every=max(1, args.progress_every),
    )


if __name__ == "__main__":
    main()
