import pytest

from tests.helpers_batching import chunk_rows


def test_chunk_rows_even_split():
    rows = [{"i": i} for i in range(4)]
    assert chunk_rows(rows, 2) == [rows[0:2], rows[2:4]]


def test_chunk_rows_rejects_zero_size():
    with pytest.raises(ValueError):
        chunk_rows([], 0)
