import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedConv2d(nn.Conv2d):
    """Causal masked conv over a raster-scanned grid. Type A excludes the center pixel
    (used for the very first layer, so it can't see the pixel it's predicting); type B
    includes it (used in every subsequent layer, since by then the center position's own
    context has already been mixed in from earlier layers)."""

    def __init__(self, mask_type: str, in_channels: int, out_channels: int, kernel_size: int, **kwargs):
        super().__init__(in_channels, out_channels, kernel_size, **kwargs)
        assert mask_type in ("A", "B")
        kH, kW = self.kernel_size
        mask = torch.ones(kH, kW)
        yc, xc = kH // 2, kW // 2
        mask[yc, xc + (0 if mask_type == "A" else 1) :] = 0
        mask[yc + 1 :, :] = 0
        self.register_buffer("mask", mask.view(1, 1, kH, kW))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.weight.data.mul_(self.mask)
        return super().forward(x)


class GatedResidualBlock(nn.Module):
    """Masked type-B conv -> split channels -> tanh*sigmoid gated activation -> residual add."""

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        self.conv = MaskedConv2d("B", channels, 2 * channels, kernel_size, padding=kernel_size // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.conv(x).chunk(2, dim=1)
        return x + torch.tanh(a) * torch.sigmoid(b)


class PixelCNNPrior(nn.Module):
    """Autoregressive categorical prior over an (grid_size x grid_size) discrete code map
    with vocabulary size K, e.g. the VQ-VAE's 8x8 code grid. 1 masked type-A 7x7 layer +
    n_blocks gated type-B 3x3 residual blocks gives receptive-field radius 3 + n_blocks,
    which fully covers an 8x8 grid (max needed offset 7) once n_blocks >= 4; default 6."""

    def __init__(self, num_codes: int, grid_size: int = 8, emb_dim: int = 64,
                 hidden_channels: int = 128, n_blocks: int = 6):
        super().__init__()
        self.K = num_codes
        self.grid_size = grid_size
        self.embedding = nn.Embedding(num_codes, emb_dim)
        self.input_conv = MaskedConv2d("A", emb_dim, hidden_channels, 7, padding=3)
        self.blocks = nn.ModuleList(
            [GatedResidualBlock(hidden_channels, 3) for _ in range(n_blocks)]
        )
        self.output_conv = nn.Conv2d(hidden_channels, num_codes, 1)

    def forward(self, code_map: torch.Tensor) -> torch.Tensor:
        """code_map: (B,H,W) long in [0,K). Returns logits (B,K,H,W)."""
        x = self.embedding(code_map).permute(0, 3, 1, 2)
        h = F.relu(self.input_conv(x))
        for block in self.blocks:
            h = block(h)
        return self.output_conv(h)

    def nll_loss(self, code_map: torch.Tensor) -> torch.Tensor:
        logits = self.forward(code_map)
        return F.cross_entropy(logits, code_map)

    @torch.no_grad()
    def sample(self, n: int, device: torch.device) -> torch.Tensor:
        """Batched ancestral sampling in raster-scan order. Returns (n, grid, grid) long codes."""
        codes = torch.zeros(n, self.grid_size, self.grid_size, dtype=torch.long, device=device)
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                logits = self.forward(codes)
                probs = F.softmax(logits[:, :, i, j], dim=1)
                codes[:, i, j] = torch.multinomial(probs, 1).squeeze(1)
        return codes
