"""Memory-efficient dataset access: chunked CSV reading and Parquet caching."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterator

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
URL_COLUMN = "url"
LABEL_COLUMN = "label"
SOURCE_COLUMN = "source"
REQUIRED_COLUMNS = (URL_COLUMN, LABEL_COLUMN, SOURCE_COLUMN)


class SchemaError(ValueError):
    """Raised when a dataset does not have the expected columns or values."""


def load_config(name: str) -> dict:
    with open(ROOT / "configs" / f"{name}.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve_paths() -> dict[str, Path]:
    cfg = load_config("dataset")
    out = {}
    for key, value in cfg["paths"].items():
        override = os.environ.get(f"SAFEURL_{key.upper()}")
        path = Path(override or value)
        out[key] = path if path.is_absolute() else ROOT / path
    return out


def validate_schema(columns: list[str]) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in columns]
    if missing:
        raise SchemaError(f"Dataset is missing required column(s): {', '.join(missing)}")


def csv_to_parquet(csv_path: Path, parquet_path: Path, force: bool = False, block_mb: int = 32) -> int:
    """Stream a CSV into Parquet one block at a time. Returns the row count."""
    csv_path, parquet_path = Path(csv_path), Path(parquet_path)
    if parquet_path.exists() and not force:
        return pq.ParquetFile(parquet_path).metadata.num_rows
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    header = pd.read_csv(csv_path, nrows=1000)
    validate_schema(list(header.columns))
    # Fix the types up front so that every streamed block shares one schema.
    types = {}
    for col in header.columns:
        if col in (URL_COLUMN, SOURCE_COLUMN, "tld"):
            types[col] = pa.string()
        else:
            types[col] = pa.float64()
    reader = pacsv.open_csv(
        csv_path,
        read_options=pacsv.ReadOptions(block_size=block_mb << 20),
        parse_options=pacsv.ParseOptions(newlines_in_values=True),
        convert_options=pacsv.ConvertOptions(column_types=types, strings_can_be_null=True),
    )
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = parquet_path.with_suffix(".parquet.tmp")
    rows = 0
    with pq.ParquetWriter(tmp, reader.schema, compression="zstd") as writer:
        for batch in reader:
            writer.write_batch(batch)
            rows += batch.num_rows
    tmp.replace(parquet_path)
    return rows


def iter_parquet(path: Path, columns: list[str] | None = None, batch_size: int = 100_000) -> Iterator[pd.DataFrame]:
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=columns):
        yield batch.to_pandas()


def file_fingerprint(path: Path, sample_mb: int = 8) -> str:
    """Fast, stable fingerprint: size plus the first, middle and last blocks."""
    path = Path(path)
    size = path.stat().st_size
    block = sample_mb << 20
    digest = hashlib.sha256(str(size).encode())
    with open(path, "rb") as fh:
        for offset in (0, max(0, size // 2 - block // 2), max(0, size - block)):
            fh.seek(offset)
            digest.update(fh.read(block))
    return digest.hexdigest()[:16]
