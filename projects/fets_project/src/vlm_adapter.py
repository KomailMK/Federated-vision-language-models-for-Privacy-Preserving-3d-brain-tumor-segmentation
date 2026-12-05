# src/vlm_adapter.py
import torch.nn as nn
import torch.nn.functional as F
import torch

class VLMAdapter(nn.Module):
    """
    Small adapter that maps encoder bottleneck features to a vector aligned with CLIP text embeddings.
    """
    def __init__(self, in_channels, proj_dim=512):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim)
        )

    def forward(self, x):
        x = self.pool(x)          # B, C, 1,1,1
        x = self.fc(x)           # B, proj_dim
        x = F.normalize(x, dim=1)
        return x