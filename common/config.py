from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch

# Absolute, independent of the caller's cwd — notebooks are executed with cwd
# set to their own directory (e.g. notebooks/), not the project root.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DATA_ROOT = str(_PROJECT_ROOT / "data")


@dataclass
class Config:
    name: str
    seed: int = 42
    data_root: str = field(default_factory=lambda: _DEFAULT_DATA_ROOT)

    # None means "use the full CIFAR-10 split"
    train_subset_size: Optional[int] = None
    test_subset_size: Optional[int] = None

    psnr_val_size: int = 1000
    fid_n: int = 10000

    batch_size_ae: int = 128
    batch_size_gan: int = 64
    num_workers: int = 4

    vae_epochs: int = 100
    vqvae_epochs: int = 100
    pixelcnn_epochs: int = 80

    # WGAN/WGAN-GP are budgeted in generator iterations, not epochs, since
    # n_critic multiplies critic steps per generator step.
    gan_iterations: int = 100_000
    n_critic: int = 5


SMOKE_TEST = Config(
    name="SMOKE_TEST",
    train_subset_size=2000,
    test_subset_size=500,
    psnr_val_size=200,
    fid_n=500,
    batch_size_ae=64,
    batch_size_gan=64,
    num_workers=0,
    vae_epochs=3,
    vqvae_epochs=3,
    pixelcnn_epochs=5,
    gan_iterations=200,
)

FULL_RUN = Config(
    name="FULL_RUN",
    train_subset_size=None,
    test_subset_size=None,
    psnr_val_size=1000,
    fid_n=10000,
    batch_size_ae=128,
    batch_size_gan=64,
    num_workers=4,
    vae_epochs=100,
    vqvae_epochs=100,
    pixelcnn_epochs=80,
    gan_iterations=100_000,
)


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def safe_device_for(op: str) -> torch.device:
    """FID's InceptionV3 forward can be unstable/unsupported on MPS; run it on CPU there."""
    d = device()
    if d.type == "mps" and op == "fid":
        return torch.device("cpu")
    return d
