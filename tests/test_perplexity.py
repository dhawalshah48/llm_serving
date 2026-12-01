import math

import pytest

from compserve.quality.perplexity import perplexity


def test_perfect_model():
    # A perfect model would have log-probabilities of 0 for all tokens (log(1) = 0)
    chunks = [[0.0, 0.0], [0.0, 0.0]]
    assert perplexity(chunks) == pytest.approx(1.0)

def test_random_model():
    chunks = [[math.log(1/8), math.log(1/8)] for i in range(8)]
    assert perplexity(chunks) == pytest.approx(8.0)

def test_first_token_none():
    chunks = [[None, math.log(1/8), math.log(1/8)]]
    assert perplexity(chunks) == pytest.approx(8.0)

def test_unequal_chunks():
    chunks = [[math.log(1/2)], [math.log(1/16), math.log(1/16), math.log(1/16)]]
    assert perplexity(chunks) == pytest.approx(2 ** (13/4))

@pytest.mark.parametrize("chunks", [[], [[None]]])
def test_no_tokens(chunks):
    with pytest.raises(ValueError, match="no tokens to score"):
        perplexity(chunks)