"""Secret keys: an integer seed (what a user/token stores) -> key vector.

The seed is expanded deterministically with a seeded PyTorch generator, so
the same seed always yields the same key and revocation = drawing a new seed.
"""
from __future__ import annotations

import secrets
from typing import Iterable

import torch
import torch.nn.functional as F


def new_key_seed() -> int:
    """Cryptographically random 63-bit seed for a new / re-issued key."""
    return secrets.randbits(63)


def key_from_seed(seed: int, dim: int) -> torch.Tensor:
    """Deterministic unit-norm Gaussian key vector ``[dim]`` from ``seed``."""
    g = torch.Generator().manual_seed(int(seed) & ((1 << 63) - 1))
    return F.normalize(torch.randn(dim, generator=g), dim=0)


def keys_from_seeds(seeds: Iterable[int], dim: int) -> torch.Tensor:
    """Stack keys for several seeds -> ``[n, dim]``."""
    return torch.stack([key_from_seed(s, dim) for s in seeds])


def random_keys(n: int, dim: int, device=None, generator: torch.Generator | None = None
                ) -> torch.Tensor:
    """Fresh random unit keys (used during training)."""
    k = torch.randn(n, dim, generator=generator)
    return F.normalize(k, dim=1).to(device) if device else F.normalize(k, dim=1)
