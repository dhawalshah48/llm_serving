import math


def perplexity(chunks: list[list[float | None]]) -> float:
    """chunks[i][j] = log-probability (natural log) of token j in text chunk i.
    None means the token had no prediction (the first token of a chunk)."""
    total_log_prob = 0.0
    total_tokens = 0

    for chunk in chunks:
        for log_prob in chunk:
            if log_prob is not None:
                total_log_prob += log_prob
                total_tokens += 1

    if total_tokens == 0:
        raise ValueError("no tokens to score")  # No tokens to evaluate, raise an error instead of returning infinite perplexity

    avg_log_prob = total_log_prob / total_tokens
    return math.exp(-avg_log_prob)  # Perplexity is exp(-average log-probability)