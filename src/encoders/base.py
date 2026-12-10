"""Encoder interface.

Every fingerprint encoder (CNN today; GNN on minutiae graphs or ViT later)
implements :class:`BaseEncoder`. Training, evaluation, the protection network
and the demo app only talk to this interface, so a new encoder only needs a
new file + one line in the registry (``src/encoders/__init__.py``).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseEncoder(nn.Module, ABC):
    """Maps a batch of fingerprint images to L2-normalised embeddings.

    Input:  float tensor ``[B, 1, H, W]`` (grayscale, already normalised).
    Output: float tensor ``[B, embedding_dim]`` with unit L2 norm.
    """

    def __init__(self, embedding_dim: int):
        super().__init__()
        self._embedding_dim = embedding_dim

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @abstractmethod
    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Return *un-normalised* embeddings ``[B, embedding_dim]``."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.features(x).float(), dim=1)

    @torch.no_grad()
    def embed(self, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """Inference helper: embeds a large tensor in chunks (eval mode)."""
        was_training = self.training
        self.eval()
        outs = [self(x[i:i + batch_size]) for i in range(0, len(x), batch_size)]
        self.train(was_training)
        return torch.cat(outs) if outs else torch.empty(0, self.embedding_dim)
