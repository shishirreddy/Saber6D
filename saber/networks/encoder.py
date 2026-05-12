"""Saber image encoders."""

import torch.nn.functional as F
from torch import nn
from torchvision import models as model_zoo


class SaberRotationEncoder(nn.Module):
    """ResNet image encoder that predicts the normalized Saber rotation latent."""

    def __init__(self, rotation_latent_dim=1000):
        super().__init__()
        self.backbone = model_zoo.resnet18(weights=model_zoo.ResNet18_Weights.DEFAULT)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, rotation_latent_dim)

    def forward(self, roi_rgb, **_):
        return F.normalize(self.backbone(roi_rgb), dim=1)
