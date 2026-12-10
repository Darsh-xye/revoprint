"""Encoder registry: add new encoders (GNN, ViT, ...) here."""
from __future__ import annotations

from typing import Callable, Dict

from .base import BaseEncoder
from .cnn import ResNet18Encoder

ENCODERS: Dict[str, Callable[..., BaseEncoder]] = {
    "resnet18": ResNet18Encoder,
    # "vit_small": ViTEncoder,      # future work
    # "minutiae_gnn": GNNEncoder,   # future work
}


def build_encoder(enc_cfg: dict, pretrained: bool | None = None) -> BaseEncoder:
    """Create an encoder from the ``encoder:`` section of the config."""
    name = enc_cfg["name"]
    if name not in ENCODERS:
        raise KeyError(f"unknown encoder '{name}', available: {sorted(ENCODERS)}")
    use_pre = enc_cfg.get("pretrained", False) if pretrained is None else pretrained
    return ENCODERS[name](embedding_dim=enc_cfg["embedding_dim"], pretrained=use_pre)


__all__ = ["BaseEncoder", "ResNet18Encoder", "ENCODERS", "build_encoder"]
