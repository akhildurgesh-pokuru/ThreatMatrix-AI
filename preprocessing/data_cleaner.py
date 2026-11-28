"""Row-level cleaning: canonical URL, label check and registrable domain.

No row is dropped here except rows that cannot be used at all (missing URL,
invalid label, empty hostname); every drop is counted and reported. Duplicate and
conflicting-label handling happens in ``split_dataset`` and only for training data.
"""
from __future__ import annotations

from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .data_loader import LABEL_COLUMN, SOURCE_COLUMN, URL_COLUMN
from .url_parser import CANONICALIZATION_VERSION, parse

SCHEMA = pa.schema([("row_id", pa.int64()), ("url", pa.string()), ("label", pa.int8()),
                    ("source", pa.string()), ("domain", pa.string())],
                   metadata={"canonicalization": CANONICALIZATION_VERSION})


def clean_records(urls: list, labels: list, sources: list, start_id: int) -> tuple[dict, Counter]:
    out = {name: [] for name in SCHEMA.names}
    dropped: Counter = Counter()
    for offset, (raw, label, source) in enumerate(zip(urls, labels, sources)):
        if raw is None or not str(raw).strip():
            dropped["missing_url"] += 1
            continue
        if label not in (0, 1):
            dropped["invalid_label"] += 1
            continue
        parsed = parse(raw)
        if not parsed.host:
            dropped["empty_hostname"] += 1
            continue
        out["row_id"].append(start_id + offset)
        out["url"].append(parsed.canonical)
        out["label"].append(int(label))
        out["source"].append(source or "unknown")
        out["domain"].append(parsed.registrable_domain)
    return out, dropped


def _work(args):
    return clean_records(*args)


def clean_parquet(source: Path, target: Path, workers: int = 6, chunk: int = 100_000) -> dict:
    """Stream ``source`` through the cleaner into ``target``. Returns drop statistics."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")

    def jobs():
        start = 0
        for batch in pq.ParquetFile(source).iter_batches(batch_size=chunk,
                                                         columns=[URL_COLUMN, LABEL_COLUMN, SOURCE_COLUMN]):
            cols = batch.to_pydict()
            yield cols[URL_COLUMN], cols[LABEL_COLUMN], cols[SOURCE_COLUMN], start
            start += batch.num_rows

    total_dropped: Counter = Counter()
    rows_in = pq.ParquetFile(source).metadata.num_rows
    rows_out = 0
    with get_context("spawn").Pool(workers) as pool, pq.ParquetWriter(tmp, SCHEMA, compression="zstd") as writer:
        # imap keeps the original order while holding only a few chunks in memory.
        for out, dropped in pool.imap(_work, jobs()):
            writer.write_table(pa.table(out, schema=SCHEMA))
            total_dropped.update(dropped)
            rows_out += len(out["row_id"])
    tmp.replace(target)
    return {"rows_in": rows_in, "rows_out": rows_out, "dropped": dict(total_dropped)}
