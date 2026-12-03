"""CIFAR-10 自建 CNN，以及仅增加 SE 通道注意力的对照版本。"""
from __future__ import annotations

import torch
from torch import nn


class SqueezeExcitation(nn.Module):
    """全局池化压缩空间信息，学习每个通道的0到1权重。"""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, attention: bool):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.attention = SqueezeExcitation(out_channels) if attention else nn.Identity()
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.attention(self.features(x)))


class SmallCNN(nn.Module):
    """三阶段双卷积模型：32x32 -> 16x16 -> 8x8 -> 4x4。"""

    def __init__(self, attention: bool = False, dropout: float = 0.2):
        super().__init__()
        self.blocks = nn.ModuleList([
            ConvBlock(3, 32, attention),
            ConvBlock(32, 64, attention),
            ConvBlock(64, 128, attention),
        ])
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(128, 10)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(layer: nn.Module) -> None:
        if isinstance(layer, nn.Conv2d):
            nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.BatchNorm2d):
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.Linear):
            nn.init.normal_(layer.weight, 0, 0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        x = self.avgpool(x).flatten(1)
        return self.classifier(self.dropout(x))


def build_model(config: dict) -> SmallCNN:
    return SmallCNN(attention=config.get("attention", False), dropout=config.get("dropout", 0.2))


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
