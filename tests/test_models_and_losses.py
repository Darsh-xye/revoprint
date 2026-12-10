import pytest
import torch
import torch.nn.functional as F

from src.encoders import build_encoder
from src.losses import (ArcFaceHead, batch_hard_triplet_loss, geometry_loss, irreversibility_loss,
                        matching_loss, unlinkability_loss)
from src.protection import Attacker, NeuralProtector, key_from_seed, random_keys
from src.protection.neural_protector import KeyMixing, fwht


def test_encoder_output_normalized():
    enc = build_encoder({"name": "resnet18", "embedding_dim": 64}, pretrained=False).eval()
    out = enc(torch.randn(3, 1, 64, 64))
    assert out.shape == (3, 64)
    assert torch.allclose(out.norm(dim=1), torch.ones(3), atol=1e-5)


def test_unknown_encoder_raises():
    with pytest.raises(KeyError):
        build_encoder({"name": "nope", "embedding_dim": 8})


def test_arcface_and_triplet_losses():
    torch.manual_seed(0)
    head = ArcFaceHead(16, 5, scale=16, margin=0.3)
    emb = torch.randn(10, 16, requires_grad=True)
    labels = torch.arange(5).repeat(2)
    loss = head(emb, labels)
    loss.backward()
    assert torch.isfinite(loss) and emb.grad is not None
    # perfectly separated clusters -> zero triplet loss
    centers = torch.eye(4)
    emb2 = torch.cat([centers, centers])
    assert batch_hard_triplet_loss(emb2, torch.arange(4).repeat(2), margin=0.3) == 0


def test_keys_deterministic_and_distinct():
    a, b = key_from_seed(123, 32), key_from_seed(123, 32)
    c = key_from_seed(124, 32)
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert abs(a.norm().item() - 1) < 1e-5


def test_fwht_orthonormal_and_mixing_inverse():
    x = torch.randn(5, 64)
    assert torch.allclose(fwht(fwht(x)), x, atol=1e-5)           # H is its own inverse
    assert torch.allclose(fwht(x).norm(dim=1), x.norm(dim=1), atol=1e-4)
    mix = KeyMixing(key_dim=16, dim=64)
    k = random_keys(5, 16)
    y = mix(x, k)
    assert torch.allclose(y.norm(dim=1), x.norm(dim=1), atol=1e-4)  # orthogonal
    assert torch.allclose(mix.inverse(y, k), x, atol=1e-4)


@pytest.mark.parametrize("conditioning,mixing", [("film", True), ("film", False), ("concat", True)])
def test_protector_shapes_and_key_dependence(conditioning, mixing):
    torch.manual_seed(0)
    p = NeuralProtector(emb_dim=32, key_dim=16, hidden_dim=64, template_dim=32, num_layers=3,
                        conditioning=conditioning, key_mixing=mixing).eval()
    e = F.normalize(torch.randn(6, 32), dim=1)
    k1, k2 = key_from_seed(1, 16), key_from_seed(2, 16)
    t1, t1b, t2 = p(e, k1), p(e, k1), p(e, k2)
    assert t1.shape == (6, 32)
    assert torch.allclose(t1.norm(dim=1), torch.ones(6), atol=1e-5)
    assert torch.allclose(t1, t1b)              # same key -> same template
    assert not torch.allclose(t1, t2)           # new key -> new template
    # constructor config round-trips
    q = NeuralProtector(**p.config())
    q.load_state_dict(p.state_dict())
    assert torch.allclose(q.eval()(e, k1), t1, atol=1e-6)


def test_key_mixing_preserves_same_key_geometry():
    torch.manual_seed(0)
    p_mix = NeuralProtector(32, 16, 64, 32, 3, key_mixing=True).eval()
    p_raw = NeuralProtector(32, 16, 64, 32, 3, key_mixing=False).eval()
    p_raw.load_state_dict({k: v for k, v in p_mix.state_dict().items() if not k.startswith("mixing")})
    e = F.normalize(torch.randn(6, 32), dim=1)
    k = key_from_seed(5, 16)
    a, b = p_mix(e, k), p_raw(e, k)
    assert torch.allclose(a @ a.t(), b @ b.t(), atol=1e-4)


def test_protection_losses_finite_and_directional():
    torch.manual_seed(0)
    labels = torch.arange(4).repeat_interleave(2)
    t = F.normalize(torch.randn(8, 16), dim=1)
    e = F.normalize(torch.randn(8, 16), dim=1)
    for v in (matching_loss(t, labels), geometry_loss(t, e), unlinkability_loss(t, t, labels),
              irreversibility_loss(t, e)):
        assert torch.isfinite(v)
    assert geometry_loss(e, e) < 1e-6
    # identical templates under two keys are maximally linkable
    assert unlinkability_loss(t, t, labels) > unlinkability_loss(t, F.normalize(torch.randn(8, 16), dim=1), labels)


def test_attacker_with_and_without_key():
    a = Attacker(template_dim=8, emb_dim=16, hidden_dim=32, num_layers=2)
    assert a(torch.randn(3, 8)).shape == (3, 16)
    ak = Attacker(template_dim=8, emb_dim=16, hidden_dim=32, num_layers=2, key_dim=4)
    assert ak(torch.randn(3, 8), torch.randn(4)).shape == (3, 16)
    with pytest.raises(ValueError):
        ak(torch.randn(3, 8))
