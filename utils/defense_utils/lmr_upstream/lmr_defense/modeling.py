"""Model construction helpers."""

import torch.nn as nn
import torchvision.models as models


def build_cifar_resnet(variant="resnet18", num_classes=10):
    variant = variant.lower()
    assert variant in {"resnet18", "resnet34", "resnet101"}
    ctor = getattr(models, variant)
    try:
        model = ctor(weights=None)
    except TypeError:
        model = ctor(pretrained=False)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def unwrap(model):
    return model.module if isinstance(model, nn.DataParallel) else model

