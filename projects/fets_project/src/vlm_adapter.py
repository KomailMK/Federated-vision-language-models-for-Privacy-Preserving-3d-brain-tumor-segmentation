# src/vlm_adapter.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class VLMAdapter(nn.Module):
    """
    Lightweight projection head mapping 3D encoder bottleneck features
    into a unit-normalized vector aligned with CLIP text embeddings.
    """

    def __init__(self, in_channels: int, proj_dim: int = 512) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.proj_dim = proj_dim
        # Preserve sequential indices (fc.1, fc.3) for full checkpoint compatibility
        self.fc = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(in_channels, proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 5:
            x = x.mean(dim=(2, 3, 4))  # (B, C) global average pooling
        x = self.fc(x)                 # (B, proj_dim)
        return F.normalize(x, p=2.0, dim=1)