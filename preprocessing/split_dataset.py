"""Leakage-safe partitioning of the training file and overlap flags for the test file.

* Training data: exact duplicates (after canonicalisation) are collapsed and URLs
  carrying both labels are removed.
* Partitions are assigned by a hash of the registrable domain, so one domain can
  never appear in two of train / validation / calibration.
* Within a partition each profile takes a deterministic, class-proportional sample
  ordered by a hash of the URL, so smaller profiles are subsets of larger ones.
* The official test file keeps every row; overlap with the training file is only
  *flagged*, so subsets can be reported separately.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import duckdb

from .data_loader import ROOT, file_fingerprint, load_config, resolve_paths

PARTITIONS = ("train", "validation", "calibration")


def _connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    tmp = ROOT / "data" / "interim" / "duckdb_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET memory_limit='2500MB'; SET threads=4; SET temp_directory='{tmp.as_posix()}'")
    con.execute("SET preserve_insertion_order=false")
    return con


def partition_case(column: str, seed: int, fractions: dict) -> str:
    train_cut = int(round(fractions["train"] * 10000))
    val_cut = train_cut + int(round(fractions["validation"] * 10000))
    bucket = f"(md5_number_lower({column} || ':{seed}') % 10000)"
    return (f"CASE WHEN {bucket} < {train_cut} THEN 'train' WHEN {bucket} < {val_cut} THEN 'validation' "
            "ELSE 'calibration' END")


def build_pool(clean_train: Path, pool_path: Path, seed: int, fractions: dict) -> dict:
    """Deduplicate the cleaned training file and assign each row to a partition."""
    con = _connect()
    src = f"read_parquet('{Path(clean_train).as_posix()}')"
    con.execute(f"""
        COPY (
          SELECT url, min(row_id) AS row_id, min(label)::TINYINT AS label,
                 arg_min(source, row_id) AS source, arg_min(domain, row_id) AS domain,
                 {partition_case('arg_min(domain, row_id)', seed, fractions)} AS partition
          FROM {src}
          GROUP BY url
          HAVING min(label) = max(label)
        ) TO '{Path(pool_path).as_posix()}' (FORMAT parquet, COMPRESSION zstd)
    """)
    total, unique = con.execute(f"SELECT count(*), count(DISTINCT url) FROM {src}").fetchone()
    conflicts, conflict_rows = con.execute(f"""
        SELECT count(*), coalesce(sum(n), 0) FROM (
          SELECT count(*) n FROM {src} GROUP BY url HAVING min(label) <> max(label))""").fetchone()
    pool = f"read_parquet('{Path(pool_path).as_posix()}')"
    per_partition = con.execute(f"""SELECT partition, label, count(*), count(DISTINCT domain)
                                    FROM {pool} GROUP BY 1, 2 ORDER BY 1, 2""").fetchall()
    shared = con.execute(f"""SELECT count(*) FROM (SELECT domain FROM {pool} GROUP BY domain
                             HAVING count(DISTINCT partition) > 1)""").fetchone()[0]
    return {
        "clean_rows": total, "unique_urls": unique, "duplicate_rows_removed": total - unique,
        "conflicting_urls_removed": conflicts, "rows_with_conflicting_urls": int(conflict_rows),
        "eligible_rows": unique - conflicts, "domains_in_multiple_partitions": shared,
        "partitions": [{"partition": p, "label": l, "rows": n, "domains": d} for p, l, n, d in per_partition],
    }


def sample_partition(con, pool_path: Path, partition: str, size: int | None, seed: int, target: Path) -> dict:
    """Write a deterministic class-proportional sample of one partition."""
    pool = f"read_parquet('{Path(pool_path).as_posix()}')"
    counts = dict(con.execute(
        f"SELECT label, count(*) FROM {pool} WHERE partition='{partition}' GROUP BY label").fetchall())
    available = sum(counts.values())
    if size is None or size >= available:
        quota = counts
    else:
        quota = {label: int(round(size * n / available)) for label, n in counts.items()}
    selects = " UNION ALL ".join(
        f"(SELECT row_id, url, label, source, domain FROM {pool} WHERE partition='{partition}' "
        f"AND label={label} ORDER BY md5_number_lower(url || ':{seed}') LIMIT {n})"
        for label, n in sorted(quota.items()))
    # Ordering by a second hash gives a fixed, label-mixed row order.
    con.execute(f"""COPY (SELECT * FROM ({selects}) ORDER BY md5_number_lower(url || ':order:{seed}'))
                    TO '{target.as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")
    rows = con.execute(f"SELECT label, count(*) FROM read_parquet('{target.as_posix()}') GROUP BY 1").fetchall()
    ids = con.execute(f"SELECT string_agg(row_id::VARCHAR, ',' ORDER BY row_id) "
                      f"FROM read_parquet('{target.as_posix()}')").fetchone()[0]
    by_label = {int(k): v for k, v in rows}
    return {"rows": sum(by_label.values()), "benign": by_label.get(0, 0), "malicious": by_label.get(1, 0),
            "available_in_partition": available, "row_id_sha256": hashlib.sha256(ids.encode()).hexdigest()[:16]}


def make_profile_splits(profile: str, force: bool = False) -> dict:
    cfg = load_config("training")
    prof = load_config(profile)
    seed = cfg["seed"]
    paths = resolve_paths()
    out_dir = ROOT / "data" / "splits" / profile
    manifest_path = out_dir / "manifest.json"
    pool_path = ROOT / "data" / "processed" / "train_pool.parquet"
    fingerprint = file_fingerprint(paths["train_csv"])
    if manifest_path.exists() and not force:
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("train_fingerprint") == fingerprint and manifest.get("seed") == seed \
                and manifest.get("requested") == prof["samples"]:
            return manifest
    out_dir.mkdir(parents=True, exist_ok=True)
    con = _connect()
    manifest = {"profile": profile, "seed": seed, "train_fingerprint": fingerprint,
                "requested": prof["samples"], "fractions": cfg["split_fractions"],
                "grouping": "registrable domain (offline public suffix list, private suffixes included)",
                "partitions": {}}
    for partition in PARTITIONS:
        manifest["partitions"][partition] = sample_partition(
            con, pool_path, partition, prof["samples"].get(partition), seed, out_dir / f"{partition}.parquet")
    manifest["split_id"] = hashlib.sha256(
        "|".join(manifest["partitions"][p]["row_id_sha256"] for p in PARTITIONS).encode()).hexdigest()[:12]
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def flag_test_overlap(clean_train: Path, clean_test: Path, target: Path) -> dict:
    """Mark each official test row whose URL or registrable domain occurs in the training file."""
    con = _connect()
    train = f"read_parquet('{Path(clean_train).as_posix()}')"
    test = f"read_parquet('{Path(clean_test).as_posix()}')"
    con.execute(f"CREATE TEMP TABLE tu AS SELECT DISTINCT url FROM {train}")
    con.execute(f"CREATE TEMP TABLE td AS SELECT DISTINCT domain FROM {train}")
    con.execute(f"""
        COPY (
          SELECT t.row_id, t.url, t.label, t.source, t.domain,
                 (tu.url IS NOT NULL) AS url_in_train, (td.domain IS NOT NULL) AS domain_in_train
          FROM {test} t LEFT JOIN tu ON t.url = tu.url LEFT JOIN td ON t.domain = td.domain
          ORDER BY t.row_id
        ) TO '{Path(target).as_posix()}' (FORMAT parquet, COMPRESSION zstd)
    """)
    res = f"read_parquet('{Path(target).as_posix()}')"
    row = con.execute(f"""SELECT count(*), count(DISTINCT url), sum(url_in_train::INT), sum(domain_in_train::INT),
                          sum((NOT url_in_train)::INT * label), sum((NOT domain_in_train)::INT * label),
                          sum(label) FROM {res}""").fetchone()
    total, unique, url_overlap, dom_overlap, mal_no_url, mal_no_dom, mal = (int(v) for v in row)
    return {"official": {"rows": total, "malicious": mal, "unique_urls": unique},
            "url_overlap_controlled": {"rows": total - url_overlap, "malicious": mal_no_url},
            "domain_overlap_controlled": {"rows": total - dom_overlap, "malicious": mal_no_dom},
            "rows_with_url_in_train": url_overlap, "rows_with_domain_in_train": dom_overlap}
