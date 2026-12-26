import pytest

from compserve.quality.chunking import make_chunks


def test_divides_evenly():
    assert make_chunks(list(range(6)), 3) == [[0, 1, 2], [3, 4, 5]]

def test_divides_unevenly():
    assert make_chunks(list(range(8)), 3) == [[0, 1, 2], [3, 4, 5]]

def test_shorter_than_one_chunk():
    assert make_chunks(list(range(2)), 3) == []

def test_chunk_len_one():
    assert make_chunks([5, 6, 7], 1) == [[5], [6], [7]]

def test_empty_input():
    assert make_chunks([], 3) == []

@pytest.mark.parametrize("chunk_len", [0, -1])
def test_invalid_chunk_len(chunk_len):
    with pytest.raises(ValueError, match="chunk_len must be at least 1"):
        make_chunks([1, 2, 3], chunk_len)