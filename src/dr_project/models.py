"""Backbones with a single binary logit head (torchvision ImageNet weights)."""
from __future__ import annotations

import torch.nn as nn
from torchvision import models as tvm

WEIGHTS = {
    "resnet50": ("resnet50", "ResNet50_Weights", "IMAGENET1K_V2"),
    "efficientnet_b0": ("efficientnet_b0", "EfficientNet_B0_Weights", "IMAGENET1K_V1"),
    "densenet121": ("densenet121", "DenseNet121_Weights", "IMAGENET1K_V1"),
    "vgg16_bn": ("vgg16_bn", "VGG16_BN_Weights", "IMAGENET1K_V1"),
    "vit_b_16": ("vit_b_16", "ViT_B_16_Weights", "IMAGENET1K_V1"),
}


def build_model(name: str, pretrained: bool = True) -> tuple[nn.Module, dict]:
    if name not in WEIGHTS:
        raise ValueError(f"unknown model {name}")
    fn_name, enum_name, tag = WEIGHTS[name]
    weights = getattr(getattr(tvm, enum_name), tag) if pretrained else None
    m = getattr(tvm, fn_name)(weights=weights)
    if name == "resnet50":
        m.fc = nn.Linear(m.fc.in_features, 1)
    elif name == "efficientnet_b0":
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
    elif name == "densenet121":
        m.classifier = nn.Linear(m.classifier.in_features, 1)
    elif name == "vgg16_bn":
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
    elif name == "vit_b_16":  # requires 224x224 input (16x16 patches)
        m.heads.head = nn.Linear(m.heads.head.in_features, 1)
    info = {
        "model": name,
        "pretrained_weights": f"torchvision.models.{enum_name}.{tag}" if pretrained else None,
        "weights_url": weights.url if weights is not None else None,
        "n_params": sum(p.numel() for p in m.parameters()),
        "n_trainable_params": sum(p.numel() for p in m.parameters() if p.requires_grad),
    }
    return m, info
