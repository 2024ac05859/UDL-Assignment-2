from typing import Iterator, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from common.config import Config

NUM_CLASSES = 10


def _class_balanced_indices(labels: np.ndarray, n_subset: int, seed: int) -> np.ndarray:
    """Deterministically pick n_subset indices, balanced across classes."""
    if n_subset % NUM_CLASSES != 0:
        raise ValueError(f"n_subset ({n_subset}) must be divisible by {NUM_CLASSES}")
    per_class = n_subset // NUM_CLASSES
    rng = np.random.RandomState(seed)
    chosen = []
    for c in range(NUM_CLASSES):
        class_idx = np.where(labels == c)[0]
        picked = rng.choice(class_idx, size=per_class, replace=False)
        chosen.append(picked)
    indices = np.concatenate(chosen)
    rng.shuffle(indices)
    return indices


def _labels_of(dataset: Dataset) -> np.ndarray:
    if isinstance(dataset, Subset):
        base_targets = np.array(dataset.dataset.targets)
        return base_targets[dataset.indices]
    return np.array(dataset.targets)


def _cifar10_datasets(cfg: Config) -> Tuple[Dataset, Dataset]:
    """Full CIFAR-10 train/test datasets, pixel values in [0,1] via ToTensor."""
    transform = transforms.ToTensor()
    train = datasets.CIFAR10(root=cfg.data_root, train=True, download=True, transform=transform)
    test = datasets.CIFAR10(root=cfg.data_root, train=False, download=True, transform=transform)
    return train, test


def get_datasets(cfg: Config) -> Tuple[Dataset, Dataset]:
    """Train/test datasets, subset (class-balanced, seeded) per cfg.*_subset_size if set."""
    train, test = _cifar10_datasets(cfg)

    if cfg.train_subset_size is not None:
        idx = _class_balanced_indices(np.array(train.targets), cfg.train_subset_size, cfg.seed)
        train = Subset(train, idx)

    if cfg.test_subset_size is not None:
        idx = _class_balanced_indices(np.array(test.targets), cfg.test_subset_size, cfg.seed + 1)
        test = Subset(test, idx)

    return train, test


def get_train_loader(cfg: Config) -> DataLoader:
    train, _ = get_datasets(cfg)
    return DataLoader(
        train,
        batch_size=cfg.batch_size_ae,
        shuffle=True,
        num_workers=cfg.num_workers,
        drop_last=True,
    )


def get_test_loader(cfg: Config, batch_size: int = None) -> DataLoader:
    _, test = get_datasets(cfg)
    return DataLoader(
        test,
        batch_size=batch_size or cfg.batch_size_ae,
        shuffle=False,
        num_workers=cfg.num_workers,
    )


def cycle_loader(loader: DataLoader) -> Iterator:
    """Yield batches forever, reshuffling each pass — used for iteration-budgeted GAN training."""
    while True:
        for batch in loader:
            yield batch


def get_gan_train_iterator(cfg: Config) -> Iterator[torch.Tensor]:
    train, _ = get_datasets(cfg)
    loader = DataLoader(
        train,
        batch_size=cfg.batch_size_gan,
        shuffle=True,
        num_workers=cfg.num_workers,
        drop_last=True,
    )
    for images, _ in cycle_loader(loader):
        yield images


def get_psnr_eval_images(cfg: Config) -> torch.Tensor:
    """Fixed seeded subset of the test set, reused identically across every beta/K run."""
    _, test = get_datasets(cfg)
    idx = _class_balanced_indices(_labels_of(test), cfg.psnr_val_size, cfg.seed + 2)
    images = torch.stack([test[i][0] for i in idx])
    return images


def get_fid_real_images(cfg: Config) -> torch.Tensor:
    """The 'real' reference set for every FID computation — fixed across all models."""
    _, test = get_datasets(cfg)
    n = min(cfg.fid_n, len(test))
    n -= n % NUM_CLASSES
    idx = _class_balanced_indices(_labels_of(test), n, cfg.seed + 3)
    images = torch.stack([test[i][0] for i in idx])
    return images
