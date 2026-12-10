"""ResNet-18 fingerprint encoder (ImageNet-pretrained)."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from .base import BaseEncoder


class ResNet18Encoder(BaseEncoder):
    """ResNet-18 backbone -> 512-d embedding (BN-neck) -> L2 normalisation.

    * Grayscale input: the pretrained RGB ``conv1`` filters are summed over the
      colour channels, which is equivalent to feeding the gray image 3 times
      but 3x cheaper.
    * The ImageNet classifier is replaced by Linear + BatchNorm1d (a common
      "embedding neck" in face/fingerprint recognition).
    """

    def __init__(self, embedding_dim: int = 512, pretrained: bool = True):
        super().__init__(embedding_dim)
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet18(weights=weights)
        conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            conv1.weight.copy_(net.conv1.weight.sum(dim=1, keepdim=True))
        net.conv1 = conv1
        net.fc = nn.Identity()
        self.backbone = net
        self.neck = nn.Sequential(nn.Dropout(0.1), nn.Linear(512, embedding_dim, bias=False),
                                  nn.BatchNorm1d(embedding_dim))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.neck(self.backbone(x))
