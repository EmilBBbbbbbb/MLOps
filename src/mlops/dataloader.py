from pathlib import Path
from typing import Any

import torch
import torchvision as tv
from torch.utils.data import DataLoader, Dataset

trans = tv.transforms.Compose(
    [
        tv.transforms.ToTensor(),
    ]
)


def get_transforms() -> tv.transforms.Compose:
    """Return default transforms for MNIST images."""
    return trans


def get_dataset(
    root: str | Path = "data",
    train: bool = True,
    download: bool = False,
    transform: tv.transforms.Compose | None = None,
) -> tv.datasets.MNIST:
    """Create and return MNIST dataset.

    Args:
        root: Root directory of dataset.
        train: If True, creates dataset from training set, otherwise test set.
        download: If True, downloads dataset from internet if not present.
        transform: Optional torchvision transform to apply.

    Returns:
        torchvision MNIST dataset instance.
    """
    if transform is None:
        transform = trans
    return tv.datasets.MNIST(
        root=str(root),
        train=train,
        download=download,
        transform=transform,
    )


def get_dataloader(
    root: str | Path = "data",
    batch_size: int = 64,
    train: bool = True,
    download: bool = False,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Create and return DataLoader for MNIST dataset.

    Args:
        root: Root directory of dataset.
        batch_size: Number of samples per batch.
        train: If True, loads training split, else test split.
        download: If True, downloads dataset if not present.
        shuffle: If True, reshuffles data every epoch.
        num_workers: Number of subprocesses for data loading.

    Returns:
        PyTorch DataLoader.
    """
    dataset = get_dataset(root=root, train=train, download=download)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )


class DummyMNISTDataset(Dataset):
    """In-memory synthetic dataset for fast, deterministic, offline testing."""

    def __init__(self, size: int = 64, num_classes: int = 10, seed: int = 42) -> None:
        self.size = size
        self.num_classes = num_classes
        generator = torch.Generator().manual_seed(seed)
        self.data: torch.Tensor = torch.rand(size, 1, 28, 28, generator=generator)
        self.targets: torch.Tensor = torch.randint(
            0, num_classes, (size,), generator=generator
        )

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.data[index], self.targets[index]


def get_dummy_dataloader(
    batch_size: int = 16,
    num_samples: int = 32,
    num_classes: int = 10,
    shuffle: bool = False,
) -> DataLoader:
    """Create a DataLoader wrapping DummyMNISTDataset."""
    dataset = DummyMNISTDataset(size=num_samples, num_classes=num_classes)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def __getattr__(name: str) -> Any:
    if name == "ds_mnist":
        return get_dataset(root="../../data", download=False)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
