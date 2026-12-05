from torch import nn
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
    mobilenet_v3_large,
    mobilenet_v3_small,
)


def build_mobilenet_v3_large(
    num_classes: int,
    pretrained: bool = True,
) -> nn.Module:
    """Create MobileNetV3-Large with its classifier sized for this dataset."""
    weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_large(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def build_mobilenet_v3_small(
    num_classes: int,
    pretrained: bool = True,
) -> nn.Module:
    """Create MobileNetV3-Small with its final linear layer adapted to num_classes."""
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def set_backbone_trainable(
    model: nn.Module,
    trainable: bool,
    unfreeze_last_blocks: int | None = None,
) -> None:
    """Toggle gradients on model.features while keeping model.classifier trainable."""
    for param in model.classifier.parameters():
        param.requires_grad = True

    features = model.features
    if not trainable:
        for param in features.parameters():
            param.requires_grad = False
        return

    if unfreeze_last_blocks is None or unfreeze_last_blocks >= len(features):
        for param in features.parameters():
            param.requires_grad = True
    else:
        split_idx = max(0, len(features) - unfreeze_last_blocks)
        for idx, block in enumerate(features):
            req_grad = idx >= split_idx
            for param in block.parameters():
                param.requires_grad = req_grad
