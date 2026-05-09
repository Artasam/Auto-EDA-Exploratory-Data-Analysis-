"""
Data Loader — AutoEDA Pro
Handles CSV, Excel, JSON with chunk-based loading for large files.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import pandas as pd
import polars as pl

from core.logger import get_logger

logger = get_logger("DataLoader")


def load_dataset(
    source: Union[str, bytes, io.BytesIO],
    file_name: str = "dataset.csv",
    chunk_size: int = 50_000,
    sample_size: Optional[int] = None,
) -> Tuple[pd.DataFrame, str, str]:
    """
    Load a dataset from file path or bytes.
    Returns: (DataFrame, file_name, file_format)
    """
    fmt = _detect_format(file_name)
    logger.info(f"Loading dataset: {file_name} (format={fmt})")

    df = _load_by_format(source, fmt, file_name, chunk_size)

    if sample_size and len(df) > sample_size * 2:
        logger.info(f"Dataset large ({len(df)} rows) — sampling {sample_size} rows for profiling")
        df_sample = df.sample(sample_size, random_state=42)
    else:
        df_sample = df

    logger.info(f"Loaded: {df.shape[0]} rows × {df.shape[1]} cols")
    return df_sample, file_name, fmt


def _detect_format(file_name: str) -> str:
    ext = Path(file_name).suffix.lower()
    mapping = {
        ".csv": "csv",
        ".tsv": "tsv",
        ".xlsx": "excel",
        ".xls": "excel",
        ".json": "json",
        ".jsonl": "jsonl",
        ".parquet": "parquet",
    }
    return mapping.get(ext, "csv")


def _load_by_format(
    source: Union[str, bytes, io.BytesIO],
    fmt: str,
    file_name: str,
    chunk_size: int,
) -> pd.DataFrame:
    if isinstance(source, bytes):
        source = io.BytesIO(source)

    if fmt == "csv":
        return _load_csv(source, chunk_size, sep=",")
    elif fmt == "tsv":
        return _load_csv(source, chunk_size, sep="\t")
    elif fmt == "excel":
        return pd.read_excel(source, nrows=None)
    elif fmt == "json":
        return _load_json(source)
    elif fmt == "jsonl":
        return _load_jsonl(source)
    elif fmt == "parquet":
        return pd.read_parquet(source)
    else:
        return _load_csv(source, chunk_size, sep=",")


def _load_csv(source: Any, chunk_size: int, sep: str = ",") -> pd.DataFrame:
    try:
        # Try using Polars for high-speed loading
        if isinstance(source, io.BytesIO):
            source.seek(0)
            df_pl = pl.read_csv(source.read(), separator=sep, ignore_errors=True, infer_schema_length=10000)
        elif isinstance(source, bytes):
            df_pl = pl.read_csv(source, separator=sep, ignore_errors=True, infer_schema_length=10000)
        else:
            df_pl = pl.read_csv(source, separator=sep, ignore_errors=True, infer_schema_length=10000)
            
        if len(df_pl) > 1_000_000:
            logger.warning("Reached 1M row limit — truncating")
            df_pl = df_pl.head(1_000_000)
            
        logger.info(f"Successfully loaded using Polars (fast path)")
        return df_pl.to_pandas()
    except Exception as e:
        logger.warning(f"Polars CSV loading failed: {e}, falling back to Pandas")
        
    # Fallback: Try detecting encoding with Pandas
    encodings = ["utf-8", "latin-1", "cp1252", "utf-16"]
    for enc in encodings:
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            chunks = []
            reader = pd.read_csv(
                source,
                sep=sep,
                chunksize=chunk_size,
                encoding=enc,
                low_memory=False,
                on_bad_lines="warn",
            )
            for chunk in reader:
                chunks.append(chunk)
                if sum(len(c) for c in chunks) >= 1_000_000:
                    logger.warning("Reached 1M row limit — truncating")
                    break
            return pd.concat(chunks, ignore_index=True)
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    raise ValueError(f"Failed to load CSV with encodings: {encodings}")


def _load_json(source: Any) -> pd.DataFrame:
    if hasattr(source, "seek"):
        source.seek(0)
    try:
        return pd.read_json(source)
    except Exception:
        if hasattr(source, "seek"):
            source.seek(0)
        data = json.load(source)
        if isinstance(data, list):
            return pd.DataFrame(data)
        elif isinstance(data, dict):
            # Try records format
            for key in ["data", "records", "rows", "items"]:
                if key in data and isinstance(data[key], list):
                    return pd.DataFrame(data[key])
            return pd.DataFrame([data])
        raise ValueError("Unsupported JSON structure")


def _load_jsonl(source: Any) -> pd.DataFrame:
    if hasattr(source, "seek"):
        source.seek(0)
    records = []
    for line in source:
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return pd.DataFrame(records)


def detect_target_column_hint(df: pd.DataFrame, file_name: str) -> Optional[str]:
    """Heuristic: guess target column from common names."""
    lower_cols = {c.lower(): c for c in df.columns}
    candidates = [
        "target", "label", "y", "class", "output", "result",
        "churn", "survived", "outcome", "fraud", "default",
        "price", "salary", "revenue", "sales",
    ]
    for cand in candidates:
        if cand in lower_cols:
            return lower_cols[cand]
    return None
