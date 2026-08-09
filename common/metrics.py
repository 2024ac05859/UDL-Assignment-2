from typing import Dict, Optional

import torch
from torchmetrics.image.fid import FrechetInceptionDistance

from common.config import safe_device_for


def psnr_per_image(x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
    """x, x_hat: (B,C,H,W) in [0,1]. Returns per-image PSNR in dB."""
    mse = (x - x_hat).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
    return 10.0 * torch.log10(1.0 / mse)


def psnr(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    return psnr_per_image(x, x_hat).mean().item()


class FIDComputer:
    """Wraps torchmetrics' FrechetInceptionDistance; feeds it batches to bound memory."""

    def __init__(self, device: Optional[torch.device] = None):
        self.device = device or safe_device_for("fid")
        self.metric = FrechetInceptionDistance(feature=2048, normalize=True).to(self.device)

    def reset(self) -> None:
        self.metric.reset()

    def _update(self, images: torch.Tensor, real: bool, batch_size: int) -> None:
        for i in range(0, images.shape[0], batch_size):
            batch = images[i : i + batch_size].to(self.device).clamp(0, 1)
            self.metric.update(batch, real=real)

    def update_real(self, images: torch.Tensor, batch_size: int = 64) -> None:
        self._update(images, real=True, batch_size=batch_size)

    def update_fake(self, images: torch.Tensor, batch_size: int = 64) -> None:
        self._update(images, real=False, batch_size=batch_size)

    def compute(self) -> float:
        return self.metric.compute().item()


def compute_fid(
    real_images: torch.Tensor,
    fake_images: torch.Tensor,
    batch_size: int = 64,
    device: Optional[torch.device] = None,
) -> float:
    fid = FIDComputer(device=device)
    fid.update_real(real_images, batch_size)
    fid.update_fake(fake_images, batch_size)
    return fid.compute()


def codebook_stats(indices: torch.Tensor, K: int) -> Dict[str, float]:
    """indices: any-shape tensor of ints in [0,K) — nearest-code assignments over a validation pass."""
    counts = torch.bincount(indices.flatten().long(), minlength=K).float()
    total = counts.sum()
    p = counts / total
    nonzero = p[p > 0]
    perplexity = torch.exp(-(nonzero * nonzero.log()).sum()).item()
    return {
        "perplexity": perplexity,
        "utilization": perplexity / K,
        "dead_code_pct": 100.0 * (counts == 0).sum().item() / K,
    }
