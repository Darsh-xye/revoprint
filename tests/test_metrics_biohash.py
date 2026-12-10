import numpy as np
import torch
import torch.nn.functional as F

from src.metrics import d_sys, d_sys_floor, eer, summarize, tar_at_far
from src.protection import biohash, hamming_similarity
from src.verification import cosine_scores, make_pairs, split_scores


def test_eer_perfect_and_random():
    e, _ = eer(np.array([0.9, 0.8, 0.95]), np.array([0.1, 0.2, 0.3]))
    assert e == 0.0
    rng = np.random.default_rng(0)
    e_rand, _ = eer(rng.normal(size=5000), rng.normal(size=5000))
    assert 0.45 < e_rand < 0.55
    e_known, _ = eer(rng.normal(2, 1, 20000), rng.normal(0, 1, 20000))
    assert abs(e_known - 0.1587) < 0.01          # Phi(-1)


def test_tar_at_far_and_summary():
    g, i = np.linspace(0.5, 1, 100), np.linspace(0, 0.6, 1000)
    assert tar_at_far(g, i, 0.01) > 0.7
    s = summarize(g, i)
    assert set(s) >= {"eer", "threshold", "tar@far=1e-3"}


def test_dsys_bounds():
    rng = np.random.default_rng(0)
    same = d_sys(rng.normal(0, 1, 20000), rng.normal(0, 1, 20000))
    separated = d_sys(rng.normal(5, 0.1, 2000), rng.normal(0, 0.1, 2000))
    assert same < 0.05 and separated > 0.95
    assert d_sys_floor(rng.normal(5, 1, 1000), rng.normal(0, 1, 1000)) < 0.15


def test_biohash_determinism_and_revocation():
    torch.manual_seed(0)
    e = F.normalize(torch.randn(4, 64), dim=1)
    b1, b2, b3 = biohash(e, 7, 32), biohash(e, 7, 32), biohash(e, 8, 32)
    assert b1.shape == (4, 32) and b1.dtype == torch.uint8
    assert torch.equal(b1, b2)
    assert hamming_similarity(b1, b1).eq(1).all()
    # a new seed gives roughly unrelated bits
    assert hamming_similarity(b1, b3).mean() < 0.8
    per_row = biohash(e, [7, 7, 8, 8], 32)
    assert torch.equal(per_row[:2], b1[:2]) and torch.equal(per_row[2:], b3[2:])


def test_pairs_and_scores():
    labels = torch.tensor([0, 0, 1, 1, 2])
    pairs = make_pairs(labels, n_ids=3, max_impostors=50, seed=0)
    assert pairs.genuine.sum() == 5
    imp_true = labels[pairs.probe[~pairs.genuine]]
    assert (imp_true != pairs.enroll[~pairs.genuine]).all()
    enroll = torch.eye(3)
    probes = torch.eye(3)[labels]
    g, i = split_scores(cosine_scores(probes, enroll, pairs), pairs)
    assert (g == 1).all() and (i == 0).all()
