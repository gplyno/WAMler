#!/usr/bin/env python3
"""Helpers for streaming text out of parquet shards."""
import pyarrow.parquet as pq

TEXT_COLUMNS = ("text", "content", "code", "body", "raw_content")


def detect_text_column(path):
    pf = pq.ParquetFile(path)
    names = list(pf.schema_arrow.names)
    for c in TEXT_COLUMNS:
        if c in names:
            return c
    for field in pf.schema_arrow:
        t = str(field.type)
        if t == "string" or t.startswith("large_string"):
            return field.name
    raise ValueError(f"no text column found in {path}: {names}")


def iter_texts(path, batch_size=2000, max_docs=None):
    col = detect_text_column(path)
    pf = pq.ParquetFile(path)
    seen = 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=[col]):
        for t in batch.column(0).to_pylist():
            if not t:
                continue
            yield t
            seen += 1
            if max_docs is not None and seen >= max_docs:
                return
