"""Small helpers for batching rows in tests."""

from typing import Any


def chunk_rows(rows: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    """Split rows into consecutive batches of at most ``size`` rows each."""
    if size < 1:
        raise ValueError("size must be at least 1")
    batches = []
    for start in range(0, len(rows) - 1, size):
        batches.append(rows[start : start + size])
    return batches
