"""ResNet-50 transfer learning model: ImageNet-pretrained backbone with a
fresh classification head for the 12-class subset.
"""

import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50


def build_model(num_classes: int, freeze_backbone: bool = True) -> nn.Module:
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


def unfreeze_layer4(model: nn.Module) -> None:
    """Unfreezes the last residual block for a light fine-tuning phase."""
    for param in model.layer4.parameters():
        param.requires_grad = True


def trainable_parameters(model: nn.Module):
    return [p for p in model.parameters() if p.requires_grad]
