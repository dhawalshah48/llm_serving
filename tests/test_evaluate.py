import json
from pathlib import Path

import httpx
import pytest

from compserve.quality.evaluate import build_request, score_chunk
from compserve.quality.perplexity import perplexity

CHUNK = [1, 2, 3]
BOS = 0
MODEL = "test-model"

def test_build_request_prompt_starts_with_bos_id():
    assert build_request(CHUNK, BOS, MODEL)["prompt"][0] == BOS

def test_build_request_len_prompt():
    assert len(build_request(CHUNK, BOS, MODEL)["prompt"]) == len(CHUNK) + 1

def test_build_request_does_not_modify_original_chunk():
    original_chunk = CHUNK.copy()
    build_request(CHUNK, BOS, MODEL)
    assert CHUNK == original_chunk

def test_build_request_chunk():
    assert build_request(CHUNK, BOS, MODEL)["prompt"][1:] == CHUNK

def test_build_request_request_matches_what_the_probe_sent():
    assert build_request(CHUNK, BOS, MODEL) == {
        "model": MODEL,
        "prompt": [BOS, 1, 2, 3],
        "max_tokens": 1,
        "temperature": 0,
        "echo": True,
        "logprobs": 1,
    }
    assert type(build_request(CHUNK, BOS, MODEL)["logprobs"]) is int

SAMPLE = json.loads((Path(__file__).parent / "fixtures" / "logprobs_sample.json").read_text())
N = len(SAMPLE["token_ids"])

def test_score_chunk_result():
    url = "http://test-url"
    chunk = SAMPLE["token_ids"][1:]
    bos_id = SAMPLE["token_ids"][0]
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=SAMPLE["response"])
    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = score_chunk(client, url, chunk, bos_id, MODEL)
    assert len(result) == 8
    assert result[0] is None
    assert perplexity([result]) == pytest.approx(20.22, rel=1e-2)

def test_score_chunk_sends_the_expected_request():
    url = "http://test-url/v1/completions"
    chunk = SAMPLE["token_ids"][1:]
    bos_id = SAMPLE["token_ids"][0]
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=SAMPLE["response"])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    score_chunk(client, url, chunk, bos_id, MODEL)

    assert len(sent) == 1
    assert sent[0].method == "POST"
    assert str(sent[0].url) == url
    assert json.loads(sent[0].content) == build_request(chunk, bos_id, MODEL)

def test_score_chunk_raises_on_server_error():
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(500)))
    with pytest.raises(httpx.HTTPStatusError):
        score_chunk(client, "http://test-url/v1/completions", [1, 2, 3], BOS, MODEL)