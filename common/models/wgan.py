import torch
import torch.nn as nn


def weights_init(m: nn.Module) -> None:
    """DCGAN-style init — default Kaiming init is tuned for classifiers, not GANs."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class Generator(nn.Module):
    """z (B, latent_dim, 1, 1) -> 32x32x3 in [-1,1] via Tanh."""

    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.latent_dim = latent_dim
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 512, 4, 1, 0), nn.BatchNorm2d(512), nn.ReLU(inplace=True),  # 4x4
            nn.ConvTranspose2d(512, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),  # 8x8
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),  # 16x16
            nn.ConvTranspose2d(128, 3, 4, 2, 1),  # 32x32
            nn.Tanh(),
        )
        self.apply(weights_init)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)

    @torch.no_grad()
    def sample(self, n: int, device: torch.device) -> torch.Tensor:
        z = torch.randn(n, self.latent_dim, 1, 1, device=device)
        return self.net(z)


class Critic(nn.Module):
    """WGAN (weight-clipping) critic — BatchNorm is fine here (only WGAN-GP's critic must avoid it).
    Raw scalar Wasserstein score, no output activation."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True),  # 16x16
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2, inplace=True),  # 8x8
            nn.Conv2d(256, 512, 4, 2, 1), nn.BatchNorm2d(512), nn.LeakyReLU(0.2, inplace=True),  # 4x4
            nn.Conv2d(512, 1, 4, 1, 0),  # scalar
        )
        self.apply(weights_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1)

    def clip_weights(self, clip_value: float = 0.01) -> None:
        for p in self.parameters():
            p.data.clamp_(-clip_value, clip_value)
