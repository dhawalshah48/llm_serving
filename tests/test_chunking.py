import pytest

from compserve.quality.chunking import make_chunks


def test_divides_evenly():
    assert make_chunks(list(range(6)), 3) == [[0, 1, 2], [3, 4, 5]]

def test_divides_unevenly():
    assert make_chunks(list(range(8)), 3) == [[0, 1, 2], [3, 4, 5]]

def test_shorter_than_one_chunk():
    assert make_chunks(list(range(2)), 3) == []

def test_empty_input():
    assert make_chunks([], 3) == []

@pytest.mark.parametrize("chunk_len", [1, 0])
def test_invalid_chunk_len(chunk_len):
    with pytest.raises(ValueError, match="chunk_len must be atleast 2"):
        make_chunks(list(range(chunk_len)), chunk_len)