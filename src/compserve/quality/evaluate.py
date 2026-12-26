import httpx

from compserve.quality.logprobs import extract_prompt_logprobs


def build_request(chunk: list[int], bos_id: int, model: str) -> dict:
    """JSON body asking vLLM for the log-probability of every token in [BOS] + chunk."""
    return {
        "model": model,
        "prompt": [bos_id] + chunk,
        "max_tokens": 1,
        "temperature": 0,
        "echo": True,
        "logprobs": 1
    }

def score_chunk(client: httpx.Client, url: str, chunk: list[int],
                bos_id: int, model: str) -> list[float | None]:
    """Send one chunk to vLLM and return one log-probability per token of [BOS] + chunk."""
    request_body = build_request(chunk, bos_id, model)
    response = client.post(url, json=request_body)
    response.raise_for_status()
    return extract_prompt_logprobs(response.json(), len(chunk) + 1)
    