"""Digest of pixel_values tensors: sha256 of the bytes, with the dtype and the shape.

The digest of each row before the share and at the forward goes into PIXEL_VALUES_CHECK.json.
"""

import hashlib
from concurrent.futures import ThreadPoolExecutor

import torch

N_THREADS = 16  # hashlib releases the GIL for large buffers


def tensor_digest(t: torch.Tensor) -> str:
    t = t.detach()
    data = t.contiguous().reshape(-1).view(torch.uint8).numpy()
    return f"{t.dtype}|{tuple(t.shape)}|{hashlib.sha256(data).hexdigest()}"


def row_digests(pixel_values: torch.Tensor, row_lengths: list[int]) -> list[str]:
    """Digest of each row slice of pixel_values concatenated along dim 0."""
    rows, start = [], 0
    for n in row_lengths:
        rows.append(pixel_values[start : start + n])
        start += n
    with ThreadPoolExecutor(max_workers=N_THREADS) as pool:
        return list(pool.map(tensor_digest, rows))
