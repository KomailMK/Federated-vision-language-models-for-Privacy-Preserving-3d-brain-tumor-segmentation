# src/vlm_adapter.py
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class VLMAdapter(nn.Module):
    """
    Lightweight projection head mapping 3D encoder bottleneck features
    into a unit-normalized vector aligned with CLIP text embeddings.
    """

    def __init__(self, in_channels: int, proj_dim: int = 512, eps: float = 1e-12) -> None:
        super().__init__()
        if in_channels <= 0 or proj_dim <= 0:
            raise ValueError(f"in_channels ({in_channels}) and proj_dim ({proj_dim}) must be positive.")
        self.in_channels = in_channels
        self.proj_dim = proj_dim
        self.eps = eps
        # Preserve sequential indices (fc.1, fc.3) for full checkpoint compatibility
        self.fc = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(in_channels, proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim),
        )

    def extra_repr(self) -> str:
        return f"in_channels={self.in_channels}, proj_dim={self.proj_dim}, eps={self.eps}"

    def freeze(self) -> "VLMAdapter":
        """Disable gradients and switch adapter to eval mode for 0-MB frozen regimes."""
        self.requires_grad_(False)
        return self.eval()

    def init_orthogonal(self) -> "VLMAdapter":
        """Apply QR semi-orthogonal weight initialization with zero biases (κ = 1.0)."""
        with torch.no_grad():
            nn.init.orthogonal_(self.fc[1].weight)
            nn.init.zeros_(self.fc[1].bias)
            nn.init.orthogonal_(self.fc[3].weight)
            nn.init.zeros_(self.fc[3].bias)
        return self

    def effective_weight(self) -> torch.Tensor:
        """Composite linear projection W_2 @ W_1 with shape (proj_dim, in_channels)."""
        return self.fc[3].weight @ self.fc[1].weight

    @torch.no_grad()
    def spectral_stats(self) -> Tuple[float, float]:
        """Return (stable_rank, condition_number) of the composite projection W_2 @ W_1."""
        sv = torch.linalg.svdvals(self.effective_weight().float())
        stable_rank = float(((sv ** 2).sum() / (sv[0] ** 2).clamp_min(1e-12)).item())
        cond_num = float((sv[0] / sv[-1].clamp_min(1e-12)).item())
        return stable_rank, cond_num

    def forward(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        if x.ndim == 5:
            x = x.mean(dim=(2, 3, 4))  # (B, C) global average pooling
        elif x.ndim != 2:
            x = x.flatten(1)
        x = self.fc[3](self.fc[2](self.fc[1](x)))  # (B, proj_dim)
        return F.normalize(x, p=2.0, dim=1, eps=self.eps) if normalize else x


if __name__ == "__main__":
    ad = VLMAdapter(in_channels=128, proj_dim=512)
    y5 = ad(torch.randn(2, 128, 8, 8, 8))
    y2 = ad(torch.randn(2, 128))
    assert y5.shape == (2, 512) and y2.shape == (2, 512)
    assert torch.allclose(y5.norm(dim=1), torch.ones(2), atol=1e-5)
    assert set(ad.state_dict().keys()) == {"fc.1.weight", "fc.1.bias", "fc.3.weight", "fc.3.bias"}
    ad.init_orthogonal().freeze()
    sr, cond = ad.spectral_stats()
    assert abs(cond - 1.0) < 1e-4 and sum(p.numel() for p in ad.parameters() if p.requires_grad) == 0
    print(f"[Self-Check OK] VLMAdapter out={tuple(y5.shape)}, ortho sr={sr:.1f}/128, cond={cond:.4f}")