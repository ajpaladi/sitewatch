"""Sentinel-2 scene classifier for FMoW categories.

Simple but effective architecture: ResNet backbone adapted for 10-band
multi-spectral input, trained from scratch on FMoW-Sentinel.

For a thesis, this is a clean baseline. You can swap in ViT, EfficientNet,
or any other backbone while keeping the same dataset/training pipeline.
"""

import torch
import torch.nn as nn
import torchvision.models as models

from site_watch.models.dataset import NUM_BANDS


class SentinelClassifier(nn.Module):
    """Multi-spectral Sentinel-2 scene classifier.

    Adapts a standard vision backbone for 10-band input by replacing
    the first conv layer. The rest of the network is standard.

    Args:
        num_classes: Number of output categories
        backbone: Which backbone to use ('resnet18', 'resnet50', 'efficientnet_b0')
        pretrained_backbone: Use ImageNet pretrained weights for layers after conv1
    """

    def __init__(
        self,
        num_classes: int = 2,
        backbone: str = "resnet18",
        pretrained_backbone: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.backbone_name = backbone

        if backbone == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained_backbone else None
            base = models.resnet18(weights=weights)
            # Replace first conv: 3 channels → 10 bands
            base.conv1 = nn.Conv2d(
                NUM_BANDS, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
            # Replace classifier head
            in_features = base.fc.in_features
            base.fc = nn.Linear(in_features, num_classes)
            self.model = base

        elif backbone == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained_backbone else None
            base = models.resnet50(weights=weights)
            base.conv1 = nn.Conv2d(
                NUM_BANDS, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
            in_features = base.fc.in_features
            base.fc = nn.Linear(in_features, num_classes)
            self.model = base

        elif backbone == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained_backbone else None
            base = models.efficientnet_b0(weights=weights)
            # EfficientNet first conv
            old_conv = base.features[0][0]
            base.features[0][0] = nn.Conv2d(
                NUM_BANDS, old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False,
            )
            in_features = base.classifier[1].in_features
            base.classifier[1] = nn.Linear(in_features, num_classes)
            self.model = base

        else:
            raise ValueError(f"Unknown backbone: {backbone}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
