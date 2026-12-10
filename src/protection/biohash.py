"""BioHashing baseline (Teoh, Ngo & Goh, 2004).

template = bits( R_key @ embedding > 0 ), where R_key is a key-seeded random
matrix with orthonormal rows. Matching score = 1 - normalised Hamming distance.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import torch


@lru_cache(maxsize=4096)
def _projection(seed: int, n_bits: int, dim: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(int(seed) & ((1 << 63) - 1))
    r = torch.randn(dim, n_bits, generator=g)
    if n_bits <= dim:
        q, _ = torch.linalg.qr(r)           # orthonormal columns
        r = q
    return r.t().contiguous()               # [n_bits, dim]


def biohash(emb: torch.Tensor, seeds: Sequence[int] | int, n_bits: int = 256) -> torch.Tensor:
    """BioHash a batch ``emb [B, D]``; ``seeds`` is one seed or one per row.

    Returns a {0,1} uint8 tensor ``[B, n_bits]``.
    """
    emb = emb.detach().float().cpu()
    b, d = emb.shape
    if isinstance(seeds, int):
        return (emb @ _projection(seeds, n_bits, d).t() > 0).to(torch.uint8)
    seeds = list(seeds)
    assert len(seeds) == b, "need one seed per embedding"
    out = torch.empty(b, n_bits, dtype=torch.uint8)
    by_seed = {}
    for i, s in enumerate(seeds):
        by_seed.setdefault(int(s), []).append(i)
    for s, idx in by_seed.items():
        idx_t = torch.tensor(idx)
        out[idx_t] = (emb[idx_t] @ _projection(s, n_bits, d).t() > 0).to(torch.uint8)
    return out


def hamming_similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Row-wise similarity in [0, 1] between bit codes ``a`` and ``b`` ([B, n])."""
    return 1.0 - (a != b).float().mean(dim=1)


def bits_to_signed(bits: torch.Tensor) -> torch.Tensor:
    """{0,1} -> {-1,+1} floats (handy as an attacker input)."""
    return bits.float() * 2 - 1
