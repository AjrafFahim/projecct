"""Torchvision transfer-learning models for six-label prediction."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

MODEL_NAMES = ("densenet121", "resnet50", "efficientnet_b0")


def create_model(name: str = "densenet121", pretrained: bool = True, num_labels: int = 6) -> nn.Module:
    key = name.lower()
    if key not in MODEL_NAMES:
        raise ValueError(f"Unknown model {name!r}; choose one of {MODEL_NAMES}")
    if key == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, num_labels)
    elif key == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_labels)
    else:
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_labels)
    return model


