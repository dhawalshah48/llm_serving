def make_chunks(token_ids: list[int], chunk_len: int) -> list[list[int]]:
    """chunk_len counts text tokens only. The start-of-text token (BOS) is added later, when the chunk is sent to the model."""
    if chunk_len < 1:
        raise ValueError("chunk_len must be at least 1")
    return [token_ids[i:i + chunk_len] for i in range(0, (len(token_ids) // chunk_len) * chunk_len, chunk_len)]