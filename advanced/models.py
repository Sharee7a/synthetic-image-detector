from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, ViT_B_16_Weights, resnet18, vit_b_16


class FrequencyAwareNet(nn.Module):
    """Fuse pretrained spatial features with a CNN over the image's Fourier spectrum."""
    def __init__(self, pretrained: bool = True):
        super().__init__()
        spatial = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.spatial = nn.Sequential(*list(spatial.children())[:-1])
        self.frequency = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.BatchNorm2d(16), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(576, 128), nn.GELU(), nn.Dropout(0.25), nn.Linear(128, 2)
        )

    def forward(self, image):
        spatial = self.spatial(image).flatten(1)
        rgb = (image * self.std + self.mean).clamp(0, 1)
        gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        spectrum = torch.log1p(torch.fft.fftshift(torch.fft.fft2(gray, norm="ortho").abs(), dim=(-2, -1)))
        spectrum = (spectrum - spectrum.mean(dim=(-2, -1), keepdim=True)) / (
            spectrum.std(dim=(-2, -1), keepdim=True) + 1e-6
        )
        frequency = self.frequency(spectrum)
        return self.classifier(torch.cat((spatial, frequency), dim=1))


def build_model(architecture: str, pretrained: bool = True):
    if architecture == "vit":
        model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
        model.heads.head = nn.Linear(model.heads.head.in_features, 2)
        return model
    if architecture == "frequency":
        return FrequencyAwareNet(pretrained=pretrained)
    raise ValueError(f"Unknown architecture: {architecture}")
