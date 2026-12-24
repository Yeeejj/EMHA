"""
ConvNeXt-Tiny score regressor -- v14, EXPLORATORY (EVALUATION_PROTOCOL.md
section 9, Deviation 17; DOCS/plans/v14_plan.txt).

torchvision convnext_tiny with ConvNeXt_Tiny_Weights[V14Config.weights];
model.features stages listed in V14Config.trainable_stages train, the
other stages stay frozen (requires_grad False, eval mode during training so
their LayerNorm/stochastic depth behave as at inference); the classifier
LayerNorm trains and its final Linear is replaced by Linear(embed_dim, 1).

Input: a batch of 1-channel crops from the project transforms (normalized
with mean 0.5 / std 0.5). The forward pass undoes that normalization,
repeats the channel to 3 and applies the ImageNet mean/std, exactly as the
v1/v12 frozen embeddings do per image; the canvas is never resized.
Output: one standardized score per crop.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from src.data.transforms import NORMALIZE_MEAN, NORMALIZE_STD
from src.features.embeddings import IMAGENET_MEAN, IMAGENET_STD
from src.utils.config import config


class ScoreConvNeXt(nn.Module):
    def __init__(self, cfg=config):
        super().__init__()
        v = cfg.score_v14
        weights = ConvNeXt_Tiny_Weights[v.weights] if v.weights else None
        net = convnext_tiny(weights=weights)
        net.classifier[-1] = nn.Linear(v.embed_dim, 1)
        self.net = net
        self.trainable = tuple(v.trainable_stages)
        n_stages = len(net.features)
        if not self.trainable or not all(0 <= i < n_stages for i in self.trainable):
            raise ValueError(f"trainable_stages must index 0..{n_stages - 1}")
        for i, stage in enumerate(net.features):
            for p in stage.parameters():
                p.requires_grad_(i in self.trainable)
        self.register_buffer(
            "in_mean", torch.tensor(NORMALIZE_MEAN).view(1, 1, 1, 1), persistent=False
        )
        self.register_buffer(
            "in_std", torch.tensor(NORMALIZE_STD).view(1, 1, 1, 1), persistent=False
        )
        self.register_buffer(
            "im_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "im_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False
        )

    def train(self, mode: bool = True):
        super().train(mode)
        for i, stage in enumerate(self.net.features):
            if i not in self.trainable:
                stage.eval()
        return self

    def param_groups(self, cfg=config) -> list:
        """AdamW groups: trained backbone stages and the head."""
        v = cfg.score_v14
        backbone = [
            p
            for i in self.trainable
            for p in self.net.features[i].parameters()
            if p.requires_grad
        ]
        head = [p for p in self.net.classifier.parameters() if p.requires_grad]
        return [
            {"params": backbone, "lr": v.lr_backbone},
            {"params": head, "lr": v.lr_head},
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.in_std + self.in_mean  # back to [0, 1]
        x = x.expand(-1, 3, -1, -1)
        x = (x - self.im_mean) / self.im_std
        return self.net(x).squeeze(1)
