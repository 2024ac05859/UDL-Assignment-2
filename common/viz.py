from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid


def show_image_grid(
    images: torch.Tensor,
    nrow: int = 8,
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
):
    """images: (B,C,H,W) in [0,1]."""
    grid = make_grid(images.detach().cpu().clamp(0, 1), nrow=nrow)
    npimg = grid.permute(1, 2, 0).numpy()
    n_rows = images.shape[0] // nrow + 1
    plt.figure(figsize=(nrow * 1.2, n_rows * 1.2))
    plt.imshow(npimg)
    plt.axis("off")
    if title:
        plt.title(title)
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.show()


def plot_curves(
    curves: Dict[str, Sequence[float]],
    xlabel: str,
    ylabel: str,
    title: str,
    save_path: Optional[Union[str, Path]] = None,
):
    plt.figure(figsize=(6, 4))
    for label, ys in curves.items():
        plt.plot(range(1, len(ys) + 1), ys, marker="o", label=label)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.show()


def plot_bar(
    labels: Sequence[str],
    values: Sequence[float],
    ylabel: str,
    title: str,
    save_path: Optional[Union[str, Path]] = None,
):
    plt.figure(figsize=(5, 4))
    plt.bar([str(l) for l in labels], values)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3, axis="y")
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.show()
