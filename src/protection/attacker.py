"""Inversion attacker: protected template -> reconstructed CNN embedding.

Two threat models are supported:
* ``use_key=False`` (default): the attacker stole the template database only.
* ``use_key=True``: the attacker also stole the victim's key (worst case).
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .neural_protector import mlp


class Attacker(nn.Module):
    def __init__(self, template_dim: int = 256, emb_dim: int = 512, hidden_dim: int = 1024,
                 num_layers: int = 3, key_dim: int = 0):
        super().__init__()
        self.use_key = key_dim > 0
        self.net = mlp(template_dim + key_dim, hidden_dim, emb_dim, num_layers)

    def forward(self, template: torch.Tensor, key: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = template.float()
        if self.use_key:
            if key is None:
                raise ValueError("this attacker was built to use the key")
            if key.dim() == 1:
                key = key.unsqueeze(0).expand(x.shape[0], -1)
            x = torch.cat([x, key], dim=1)
        return F.normalize(self.net(x), dim=1)
