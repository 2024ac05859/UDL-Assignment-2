from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1, 1, 0),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class VQVAEEncoder(nn.Module):
    """32x32x3 -> 8x8xD (4x spatial downsampling)."""

    def __init__(self, embedding_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),  # 16x16
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),  # 8x8
            ResBlock(256),
            ResBlock(256),
            nn.Conv2d(256, embedding_dim, 1, 1, 0),  # 8x8xD
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VQVAEDecoder(nn.Module):
    def __init__(self, embedding_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(embedding_dim, 256, 1, 1, 0),
            ResBlock(256),
            ResBlock(256),
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),  # 16x16
            nn.ConvTranspose2d(128, 3, 4, 2, 1),  # 32x32
            nn.Sigmoid(),
        )

    def forward(self, z_q: torch.Tensor) -> torch.Tensor:
        return self.net(z_q)


class VectorQuantizer(nn.Module):
    def __init__(self, num_codes: int, embedding_dim: int, commitment_cost: float = 0.25):
        super().__init__()
        self.K = num_codes
        self.D = embedding_dim
        self.commitment_cost = commitment_cost
        self.embedding = nn.Embedding(num_codes, embedding_dim)
        self.embedding.weight.data.uniform_(-1.0 / num_codes, 1.0 / num_codes)

    def forward(self, z_e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """z_e: (B,D,H,W). Returns (straight-through z_q, vq_loss, code indices (B,H,W))."""
        B, D, H, W = z_e.shape
        flat = z_e.permute(0, 2, 3, 1).reshape(-1, D)  # (B*H*W, D)

        dist = (
            flat.pow(2).sum(1, keepdim=True)
            - 2 * flat @ self.embedding.weight.t()
            + self.embedding.weight.pow(2).sum(1)
        )
        indices_flat = dist.argmin(dim=1)  # (B*H*W,)
        z_q_flat = self.embedding(indices_flat)
        z_q = z_q_flat.view(B, H, W, D).permute(0, 3, 1, 2).contiguous()

        # codebook loss moves codes toward (detached) encoder output;
        # commitment loss moves encoder output toward (detached) codes.
        codebook_loss = F.mse_loss(z_q, z_e.detach())
        commitment_loss = F.mse_loss(z_e, z_q.detach())
        vq_loss = codebook_loss + self.commitment_cost * commitment_loss

        z_q_st = z_e + (z_q - z_e).detach()  # straight-through: grad bypasses the argmin
        indices = indices_flat.view(B, H, W)
        return z_q_st, vq_loss, indices


class VQVAE(nn.Module):
    def __init__(self, num_codes: int = 512, embedding_dim: int = 64, commitment_cost: float = 0.25):
        super().__init__()
        self.K = num_codes
        self.D = embedding_dim
        self.encoder = VQVAEEncoder(embedding_dim)
        self.quantizer = VectorQuantizer(num_codes, embedding_dim, commitment_cost)
        self.decoder = VQVAEDecoder(embedding_dim)

    def forward(self, x: torch.Tensor):
        z_e = self.encoder(x)
        z_q_st, vq_loss, indices = self.quantizer(z_e)
        x_hat = self.decoder(z_q_st)
        return x_hat, vq_loss, indices

    @torch.no_grad()
    def encode_indices(self, x: torch.Tensor) -> torch.Tensor:
        z_e = self.encoder(x)
        _, _, indices = self.quantizer(z_e)
        return indices

    @torch.no_grad()
    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        """indices: (B,H,W) int64 code indices -> reconstructed images."""
        z_q = self.quantizer.embedding(indices).permute(0, 3, 1, 2).contiguous()
        return self.decoder(z_q)


def vqvae_loss(x: torch.Tensor, x_hat: torch.Tensor, vq_loss: torch.Tensor):
    recon = F.mse_loss(x_hat, x)
    return recon + vq_loss, recon
