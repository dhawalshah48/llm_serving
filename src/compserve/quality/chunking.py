def make_chunks(token_ids: list[int], chunk_len: int) -> list[list[int]]:
    """Split token_ids into consecutive, non-overlapping chunks of chunk_len."""
    if chunk_len < 2:
        raise ValueError("chunk_len must be atleast 2")
    return [token_ids[i:i + chunk_len] for i in range(0, (len(token_ids) // chunk_len) * chunk_len, chunk_len)]