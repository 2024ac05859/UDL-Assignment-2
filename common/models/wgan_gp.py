import torch
import torch.nn as nn

from common.models.wgan import weights_init


class CriticGP(nn.Module):
    """WGAN-GP critic — BatchNorm is deliberately avoided: it mixes per-sample statistics
    across the batch, which conflicts with the gradient penalty's requirement of a genuinely
    per-sample gradient norm on interpolated points. GroupNorm(1, C) is used instead — this is
    mathematically LayerNorm over (C,H,W) per sample, the standard WGAN-GP substitute."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 128, 4, 2, 1), nn.GroupNorm(1, 128), nn.LeakyReLU(0.2, inplace=True),  # 16x16
            nn.Conv2d(128, 256, 4, 2, 1), nn.GroupNorm(1, 256), nn.LeakyReLU(0.2, inplace=True),  # 8x8
            nn.Conv2d(256, 512, 4, 2, 1), nn.GroupNorm(1, 512), nn.LeakyReLU(0.2, inplace=True),  # 4x4
            nn.Conv2d(512, 1, 4, 1, 0),  # scalar
        )
        self.apply(weights_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1)


def gradient_penalty(
    critic: nn.Module, real: torch.Tensor, fake: torch.Tensor, device: torch.device
) -> torch.Tensor:
    B = real.size(0)
    eps = torch.rand(B, 1, 1, 1, device=device)
    interpolates = (eps * real + (1 - eps) * fake).requires_grad_(True)
    scores = critic(interpolates)
    grads = torch.autograd.grad(
        outputs=scores,
        inputs=interpolates,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
    )[0]
    grads = grads.view(B, -1)
    return ((grads.norm(2, dim=1) - 1) ** 2).mean()
