import copy
import json
from pathlib import Path

import pytest

from compserve.quality.logprobs import extract_prompt_logprobs
from compserve.quality.perplexity import perplexity

SAMPLE = json.loads((Path(__file__).parent / "fixtures" / "logprobs_sample.json").read_text())
N = len(SAMPLE["token_ids"])


def test_returns_one_value_per_prompt_token():
    result = extract_prompt_logprobs(SAMPLE["response"], N)
    assert len(result) == N
    assert result[0] is None

def test_gen_token_value_not_included():
    result = extract_prompt_logprobs(SAMPLE["response"], N)
    assert result[-1] != SAMPLE["response"]["choices"][0]["logprobs"]["token_logprobs"][-1]

def test_perplexity_of_sample():
    result = extract_prompt_logprobs(SAMPLE["response"], N)
    assert perplexity([result]) == pytest.approx(20.22, rel=1e-2)

@pytest.mark.parametrize("n_prompt_tokens", [N + 1, N - 1])
def test_raises_if_wrong_number_of_prompt_tokens(n_prompt_tokens):
    with pytest.raises(ValueError, match="response has different number of prompt tokens than n_prompt_tokens"):
        extract_prompt_logprobs(SAMPLE["response"], n_prompt_tokens)

def test_raises_if_fewer_logprobs_than_prompt_tokens():
    response = copy.deepcopy(SAMPLE["response"])
    response["choices"][0]["logprobs"]["token_logprobs"] = response["choices"][0]["logprobs"]["token_logprobs"][:N-1]
    with pytest.raises(ValueError, match="response has fewer logprobs than n_prompt_tokens"):
        extract_prompt_logprobs(response, N)