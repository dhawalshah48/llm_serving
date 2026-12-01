def extract_prompt_logprobs(response: dict, n_prompt_tokens: int) -> list[float | None]:
    """Return one log-probability per prompt token from a vLLM completions response."""
    if len(response["choices"][0]["logprobs"]["token_logprobs"]) < n_prompt_tokens:
        raise ValueError("response has fewer logprobs than n_prompt_tokens")
    if response["usage"]["prompt_tokens"] != n_prompt_tokens:
        raise ValueError("response has different number of prompt tokens than n_prompt_tokens")

    return response["choices"][0]["logprobs"]["token_logprobs"][:n_prompt_tokens]