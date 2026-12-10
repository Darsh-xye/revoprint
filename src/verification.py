"""Verification pairs and scores (shared by training validation and evaluation).

Protocol: every identity has one enrollment sample; every other sample is a
probe. A genuine comparison = probe vs its own identity's enrollment;
an impostor comparison = probe vs a *different* identity's enrollment
(randomly sub-sampled to ``max_impostors``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass
class Pairs:
    probe: torch.Tensor      # index into the probe array
    enroll: torch.Tensor     # index into the enrollment array (= identity id)
    genuine: torch.Tensor    # bool


def make_pairs(probe_labels: torch.Tensor, n_ids: int, max_impostors: int,
               seed: int = 0) -> Pairs:
    """All genuine pairs + up to ``max_impostors`` random impostor pairs."""
    g = torch.Generator().manual_seed(seed)
    n = len(probe_labels)
    gen_probe = torch.arange(n)
    gen_enroll = probe_labels.clone()
    if n_ids < 2 or n == 0:
        imp_probe = torch.empty(0, dtype=torch.long)
        imp_enroll = torch.empty(0, dtype=torch.long)
    else:
        m = max(1, min(max_impostors, n * (n_ids - 1)))
        imp_probe = torch.randint(n, (m,), generator=g)
        # shift by 1..n_ids-1 so the claimed identity is never the true one
        shift = torch.randint(1, n_ids, (m,), generator=g)
        imp_enroll = (probe_labels[imp_probe] + shift) % n_ids
    return Pairs(torch.cat([gen_probe, imp_probe]), torch.cat([gen_enroll, imp_enroll]),
                 torch.cat([torch.ones(n, dtype=torch.bool), torch.zeros(len(imp_probe), dtype=torch.bool)]))


def cosine_scores(probe_feat: torch.Tensor, enroll_feat: torch.Tensor, pairs: Pairs,
                  chunk: int = 65536) -> torch.Tensor:
    """Cosine similarity for each pair (features assumed L2-normalised)."""
    out = []
    for i in range(0, len(pairs.probe), chunk):
        p = probe_feat[pairs.probe[i:i + chunk]]
        e = enroll_feat[pairs.enroll[i:i + chunk]]
        out.append((p * e).sum(dim=1))
    return torch.cat(out) if out else torch.empty(0)


def pairwise_scores(score_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
                    pairs: Pairs, chunk: int = 16384) -> torch.Tensor:
    """Generic version: ``score_fn(probe_idx, enroll_idx) -> scores``."""
    out = [score_fn(pairs.probe[i:i + chunk], pairs.enroll[i:i + chunk])
           for i in range(0, len(pairs.probe), chunk)]
    return torch.cat(out) if out else torch.empty(0)


def split_scores(scores: torch.Tensor, pairs: Pairs):
    """-> (genuine_scores, impostor_scores)."""
    return scores[pairs.genuine], scores[~pairs.genuine]


@torch.no_grad()
def protected_scores(protector, probe_emb: torch.Tensor, enroll_emb: torch.Tensor,
                     id_keys: torch.Tensor, pairs: Pairs, probe_labels: torch.Tensor,
                     mode: str = "claimed", device="cpu", chunk: int = 16384) -> torch.Tensor:
    """Scores of the neural protection scheme.

    Enrollment template of identity j = P(enroll_emb[j], key_j).
    ``mode="claimed"``: the probe is protected with the CLAIMED identity's key
    (the system/token key is known to the attacker = "stolen-key" scenario,
    the hardest and the one reported as the main result).
    ``mode="own"``: impostors present their OWN key (optimistic token scenario).
    """
    protector.eval()
    dev = torch.device(device)
    enroll_t = protector(enroll_emb.to(dev), id_keys.to(dev)).cpu()
    out = []
    for i in range(0, len(pairs.probe), chunk):
        pi, ei = pairs.probe[i:i + chunk], pairs.enroll[i:i + chunk]
        kid = ei if mode == "claimed" else probe_labels[pi]
        t = protector(probe_emb[pi].to(dev), id_keys[kid].to(dev)).cpu()
        out.append((t * enroll_t[ei]).sum(dim=1))
    return torch.cat(out) if out else torch.empty(0)
