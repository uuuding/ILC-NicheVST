from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def _weights_for_backbone(backbone: str, pretrained: bool):
    if not pretrained:
        return None
    if backbone == "resnet18":
        return models.ResNet18_Weights.IMAGENET1K_V1
    if backbone == "resnet50":
        return models.ResNet50_Weights.IMAGENET1K_V2
    if backbone == "convnext_tiny":
        return models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
    if backbone == "convnext_small":
        return models.ConvNeXt_Small_Weights.IMAGENET1K_V1
    if backbone == "efficientnet_b0":
        return models.EfficientNet_B0_Weights.IMAGENET1K_V1
    if backbone == "efficientnet_b3":
        return models.EfficientNet_B3_Weights.IMAGENET1K_V1
    raise ValueError(f"pretrained weights are not configured for backbone={backbone}")


def build_patch_model(backbone: str = "resnet18", out_dim: int = 5, pretrained: bool = False) -> nn.Module:
    """Build a patch-level model that outputs raw logits for cell-type proportions."""

    if backbone == "resnet18":
        model = models.resnet18(weights=_weights_for_backbone(backbone, pretrained))
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, out_dim)
        return model

    if backbone == "resnet50":
        model = models.resnet50(weights=_weights_for_backbone(backbone, pretrained))
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, out_dim)
        return model

    if backbone in {"convnext_tiny", "convnext_small"}:
        builder = models.convnext_tiny if backbone == "convnext_tiny" else models.convnext_small
        model = builder(weights=_weights_for_backbone(backbone, pretrained))
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, out_dim)
        return model

    if backbone in {"efficientnet_b0", "efficientnet_b3"}:
        builder = models.efficientnet_b0 if backbone == "efficientnet_b0" else models.efficientnet_b3
        model = builder(weights=_weights_for_backbone(backbone, pretrained))
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, out_dim)
        return model

    raise ValueError(f"Unsupported backbone: {backbone}")


def extract_penultimate_features(model: nn.Module, images: torch.Tensor, backbone: str) -> torch.Tensor:
    """Return the feature vector immediately before the classifier head.

    The project uses vanilla torchvision backbones with their final classifier
    replaced. Keeping feature extraction here avoids fragile forward hooks in
    downstream projection scripts.
    """

    if backbone in {"resnet18", "resnet50"}:
        x = model.conv1(images)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        x = model.layer4(x)
        x = model.avgpool(x)
        return torch.flatten(x, 1)

    if backbone in {"convnext_tiny", "convnext_small"}:
        x = model.features(images)
        x = model.avgpool(x)
        return torch.flatten(x, 1)

    if backbone in {"efficientnet_b0", "efficientnet_b3"}:
        x = model.features(images)
        x = model.avgpool(x)
        return torch.flatten(x, 1)

    raise ValueError(f"Unsupported backbone for feature extraction: {backbone}")


def forward_patch_model_with_features(model: nn.Module, images: torch.Tensor, backbone: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a patch classifier and also return the classifier-facing features.

    This mirrors the native torchvision forward path closely enough that adding
    feature-level auxiliary losses does not change the saved checkpoint format.
    """

    if backbone in {"resnet18", "resnet50"}:
        features = extract_penultimate_features(model, images, backbone)
        logits = model.fc(features)
        return logits, features

    if backbone in {"convnext_tiny", "convnext_small"}:
        x = model.features(images)
        x = model.avgpool(x)
        features = model.classifier[:-1](x)
        logits = model.classifier[-1](features)
        return logits, features

    if backbone in {"efficientnet_b0", "efficientnet_b3"}:
        x = model.features(images)
        x = model.avgpool(x)
        features = torch.flatten(x, 1)
        logits = model.classifier(features)
        return logits, features

    raise ValueError(f"Unsupported backbone for feature extraction: {backbone}")


def logits_to_proportions(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits, dim=1)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class LightUNet(nn.Module):
    """Small U-Net for STHELAR binary cell/nuclei candidate masks."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        c = int(base_channels)
        self.enc1 = ConvBlock(in_channels, c)
        self.enc2 = ConvBlock(c, c * 2)
        self.enc3 = ConvBlock(c * 2, c * 4)
        self.enc4 = ConvBlock(c * 4, c * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(c * 8, c * 16)
        self.up4 = UpBlock(c * 16, c * 8, c * 8)
        self.up3 = UpBlock(c * 8, c * 4, c * 4)
        self.up2 = UpBlock(c * 4, c * 2, c * 2)
        self.up1 = UpBlock(c * 2, c, c)
        self.head = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.up4(b, e4)
        d3 = self.up3(d4, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)
        return self.head(d1)


def build_segmentation_model(model_name: str = "light_unet", base_channels: int = 32) -> nn.Module:
    if model_name == "light_unet":
        return LightUNet(base_channels=base_channels)
    if model_name == "light_unet_aux":
        return LightUNet(out_channels=3, base_channels=base_channels)
    raise ValueError(f"Unsupported segmentation model: {model_name}")
