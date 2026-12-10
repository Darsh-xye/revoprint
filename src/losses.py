"""Loss functions.

Encoder:     ArcFace (additive angular margin) and batch-hard triplet (fallback).
Protection:  matching, geometry preservation, unlinkability/revocability and
             irreversibility (adversarial) terms, plus the attacker loss.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Encoder losses
# --------------------------------------------------------------------------- #
class ArcFaceHead(nn.Module):
    """ArcFace: logits = s * cos(theta + m) for the true class, s * cos(theta) else.

    Deng et al., "ArcFace: Additive Angular Margin Loss for Deep Face
    Recognition", CVPR 2019. Computed in float32 for AMP stability.
    """

    def __init__(self, embedding_dim: int, num_classes: int, scale: float = 32.0,
                 margin: float = 0.3):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.s, self.m = scale, margin
        self.cos_m, self.sin_m = math.cos(margin), math.sin(margin)
        self.th = math.cos(math.pi - margin)          # keep theta + m < pi
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cos = F.linear(F.normalize(emb.float(), dim=1), F.normalize(self.weight.float(), dim=1))
        cos = cos.clamp(-1 + 1e-7, 1 - 1e-7)
        sin = torch.sqrt(1.0 - cos * cos)
        phi = cos * self.cos_m - sin * self.sin_m      # cos(theta + m)
        phi = torch.where(cos > self.th, phi, cos - self.mm)
        onehot = F.one_hot(labels, cos.shape[1]).to(cos.dtype)
        logits = self.s * (onehot * phi + (1 - onehot) * cos)
        return F.cross_entropy(logits, labels)


def batch_hard_triplet_loss(emb: torch.Tensor, labels: torch.Tensor,
                            margin: float = 0.3) -> torch.Tensor:
    """Hermans et al. 2017: hardest positive & hardest negative per anchor."""
    emb = F.normalize(emb.float(), dim=1)
    dist = 2 - 2 * emb @ emb.t()                      # squared euclidean on the sphere
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    hardest_pos = (dist * (same & ~eye)).max(dim=1).values
    hardest_neg = dist.masked_fill(same, float("inf")).min(dim=1).values
    valid = torch.isfinite(hardest_neg) & (same & ~eye).any(dim=1)
    if not valid.any():
        return emb.sum() * 0.0
    return F.relu(hardest_pos - hardest_neg + margin)[valid].mean()


# --------------------------------------------------------------------------- #
# Protection losses
# --------------------------------------------------------------------------- #
def _pair_masks(labels: torch.Tensor):
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    return same & ~eye, ~same


def matching_loss(t: torch.Tensor, labels: torch.Tensor, margin_pos: float = 0.6,
                  margin_neg: float = 0.2) -> torch.Tensor:
    """Same finger + same key -> cosine above ``margin_pos``;
    different fingers (same key, i.e. impostor or stolen key) -> below ``margin_neg``.
    Uses a smooth (softplus) hinge so every pair keeps a small gradient."""
    sim = t @ t.t()
    pos, neg = _pair_masks(labels)
    l_pos = F.softplus(10 * (margin_pos - sim[pos])).mean() / 10 if pos.any() else sim.sum() * 0
    l_neg = F.softplus(10 * (sim[neg] - margin_neg)).mean() / 10 if neg.any() else sim.sum() * 0
    return l_pos + l_neg


def geometry_loss(t: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """Under one key, template cosines should mirror the CNN embedding cosines.
    This keeps the accuracy of the unprotected system."""
    return F.mse_loss(t @ t.t(), (e @ e.t()).detach())


def unlinkability_loss(t_key1: torch.Tensor, t_key2: torch.Tensor,
                       labels: torch.Tensor) -> torch.Tensor:
    """Same finger, DIFFERENT keys -> templates should look unrelated (cos ~ 0).

    This one term gives both revocability (an old leaked template does not
    match the re-issued one) and unlinkability (templates of one finger in
    two databases cannot be linked). Squared cosine also punishes strongly
    *negative* similarity, which would itself be a linkable signal."""
    cross = t_key1 @ t_key2.t()
    same = labels[:, None] == labels[None, :]
    return (cross[same] ** 2).mean()


def reconstruction_cosine(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(pred, target, dim=1)


def attacker_loss(pred_emb: torch.Tensor, true_emb: torch.Tensor) -> torch.Tensor:
    """Attacker wants its reconstruction to point the same way as the embedding."""
    return (1 - reconstruction_cosine(pred_emb, true_emb)).mean()


def irreversibility_loss(pred_emb: torch.Tensor, true_emb: torch.Tensor) -> torch.Tensor:
    """Protector wants the attacker's reconstruction to be *uninformative*
    (cos ~ 0). Squared so that an anti-correlated reconstruction (which an
    attacker could simply negate) is also penalised."""
    return (reconstruction_cosine(pred_emb, true_emb) ** 2).mean()
