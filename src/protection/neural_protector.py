"""Neural template protection: (embedding, secret key) -> protected template."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal fast Walsh-Hadamard transform over the last dim (power of 2)."""
    n = x.shape[-1]
    assert n & (n - 1) == 0, "template_dim must be a power of two for key mixing"
    shape = x.shape
    h = 1
    while h < n:
        x = x.reshape(-1, n // (2 * h), 2, h)
        a, b = x[:, :, 0, :], x[:, :, 1, :]
        x = torch.stack([a + b, a - b], dim=2)
        h *= 2
    return x.reshape(shape) / n ** 0.5


class KeyMixing(nn.Module):
    """Key-seeded structured random rotation  R_k = H D3 H D2 H D1.

    ``D_i`` are diagonal +/-1 matrices whose signs come from the key vector
    (signs of a fixed, public random projection of the key), ``H`` is the
    orthonormal Hadamard matrix. ``R_k`` is orthogonal, so under ONE key all
    cosine similarities are preserved exactly (no accuracy loss), while for an
    unknown key the output is spread almost uniformly over the sphere and two
    different keys give nearly orthogonal templates.
    """

    def __init__(self, key_dim: int, dim: int, rounds: int = 3, seed: int = 1234):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("proj", torch.randn(key_dim, rounds * dim, generator=g))
        self.rounds, self.dim = rounds, dim

    def signs(self, key: torch.Tensor) -> torch.Tensor:
        s = torch.sign(key.float() @ self.proj)
        return torch.where(s == 0, torch.ones_like(s), s).view(-1, self.rounds, self.dim)

    def forward(self, x: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        d = self.signs(key)
        for r in range(self.rounds):
            x = fwht(x * d[:, r])
        return x

    def inverse(self, y: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        """Exact inverse (needs the key) - used to model a stolen-key attacker."""
        d = self.signs(key)
        for r in reversed(range(self.rounds)):
            y = fwht(y) * d[:, r]      # H is symmetric & orthonormal -> H^-1 = H
        return y


def mlp(in_dim: int, hidden: int, out_dim: int, layers: int, dropout: float = 0.0) -> nn.Sequential:
    """Linear -> LayerNorm -> GELU blocks, then a final Linear."""
    mods, d = [], in_dim
    for _ in range(max(layers - 1, 0)):
        mods += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU()]
        if dropout > 0:
            mods.append(nn.Dropout(dropout))
        d = hidden
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


class NeuralProtector(nn.Module):
    """MLP over ``[embedding, key]`` -> unit-norm protected template.

    Two ways of injecting the key (``conditioning``):

    * ``"film"`` (default): the key vector is mapped by a small key network to
      per-layer gates in [-1, 1] that multiply the hidden units of the MLP
      (FiLM-style conditioning). Multiplicative, key-specific sign/scale
      patterns act like a key-specific random rotation of the feature space:
      under ONE key the geometry (and so accuracy) can be preserved, while two
      different keys give almost orthogonal templates (revocability +
      unlinkability).
    * ``"concat"``: the plain MLP on the concatenation ``[embedding, key]``.
      Kept for comparison; in our sanity runs it learned to largely ignore the
      key (cross-key similarity stayed high), see DECISIONS.md.

    ``key_mixing=True`` (default) finishes with :class:`KeyMixing`, a
    key-seeded orthogonal rotation; see DECISIONS.md for why it was added.

    Only the output template is stored; the embedding and the key are
    discarded (the key lives with the user / token, not in the database).
    """

    def __init__(self, emb_dim: int = 512, key_dim: int = 128, hidden_dim: int = 1024,
                 template_dim: int = 256, num_layers: int = 3, dropout: float = 0.0,
                 conditioning: str = "film", key_mixing: bool = True):
        super().__init__()
        self.emb_dim, self.key_dim, self.template_dim = emb_dim, key_dim, template_dim
        self.conditioning = conditioning
        self._cfg = dict(emb_dim=emb_dim, key_dim=key_dim, hidden_dim=hidden_dim,
                         template_dim=template_dim, num_layers=num_layers, dropout=dropout,
                         conditioning=conditioning, key_mixing=key_mixing)
        self.mixing = KeyMixing(key_dim, template_dim) if key_mixing else None
        n_hidden = max(num_layers - 1, 1)
        if conditioning == "concat":
            self.key_net = nn.Sequential(nn.Linear(key_dim, hidden_dim // 2), nn.GELU())
            self.net = mlp(emb_dim + hidden_dim // 2, hidden_dim, template_dim, num_layers, dropout)
        elif conditioning == "film":
            # [embedding, key] -> first hidden layer (key also enters additively)
            self.inp = nn.Linear(emb_dim + key_dim, hidden_dim)
            self.blocks = nn.ModuleList(
                nn.Linear(hidden_dim, hidden_dim) for _ in range(n_hidden - 1))
            self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(n_hidden))
            self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            self.key_net = nn.Sequential(nn.Linear(key_dim, hidden_dim), nn.GELU(),
                                         nn.Linear(hidden_dim, hidden_dim * n_hidden))
            self.out = nn.Linear(hidden_dim, template_dim)
            self.n_hidden, self.hidden_dim = n_hidden, hidden_dim
        else:
            raise ValueError(f"unknown conditioning '{conditioning}'")

    def forward(self, emb: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        """``emb`` [B, emb_dim]; ``key`` [B, key_dim] or [key_dim] (broadcast)."""
        if key.dim() == 1:
            key = key.unsqueeze(0).expand(emb.shape[0], -1)
        emb, key = emb.float(), key.float()
        if self.conditioning == "concat":
            return self._finish(self.net(torch.cat([emb, self.key_net(key)], dim=1)), key)
        # key-dependent gates in [-1, 1], one vector per hidden layer
        gates = torch.tanh(self.key_net(key) * 3.0).chunk(self.n_hidden, dim=1)
        h = self.inp(torch.cat([emb, key], dim=1))
        for i in range(self.n_hidden):
            h = h * gates[i]
            h = self.drop(F.gelu(self.norms[i](h)))
            if i < len(self.blocks):
                h = self.blocks[i](h)
        return self._finish(self.out(h), key)

    def _finish(self, m: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        """Normalise, then apply the key-seeded orthogonal mixing (if enabled)."""
        m = F.normalize(m, dim=1)
        return self.mixing(m, key) if self.mixing is not None else m

    def config(self) -> dict:
        """Constructor arguments, stored next to the weights in checkpoints."""
        return dict(self._cfg)
