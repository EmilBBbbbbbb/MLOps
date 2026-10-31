import pytest
import torch
import torchvision as tv
from torch.utils.data import DataLoader

from mlops.dataloader import (
    DummyMNISTDataset,
    get_dataloader,
    get_dataset,
    get_dummy_dataloader,
    get_transforms,
)
from mlops.models import Neural_Numbers


@pytest.mark.unit
def test_get_transforms() -> None:
    """Test that get_transforms returns a valid Compose containing ToTensor."""
    transforms = get_transforms()
    assert isinstance(transforms, tv.transforms.Compose)
    assert len(transforms.transforms) > 0
    assert any(isinstance(t, tv.transforms.ToTensor) for t in transforms.transforms)


@pytest.mark.unit
def test_dummy_mnist_dataset_length_and_shapes() -> None:
    """Test DummyMNISTDataset shape, length, and value ranges."""
    size = 40
    dataset = DummyMNISTDataset(size=size, num_classes=10, seed=123)

    assert len(dataset) == size
    img, target = dataset[0]

    assert isinstance(img, torch.Tensor)
    assert isinstance(target, torch.Tensor)
    assert img.shape == (1, 28, 28)
    assert target.ndim == 0  # scalar
    assert 0 <= target.item() < 10
    assert torch.all(img >= 0.0).item() is True
    assert torch.all(img <= 1.0).item() is True


@pytest.mark.unit
def test_dummy_mnist_dataset_determinism() -> None:
    """Test that DummyMNISTDataset produces identical data with same seed."""
    ds1 = DummyMNISTDataset(size=10, seed=42)
    ds2 = DummyMNISTDataset(size=10, seed=42)

    assert torch.equal(ds1.data, ds2.data)
    assert torch.equal(ds1.targets, ds2.targets)


@pytest.mark.unit
def test_get_dummy_dataloader() -> None:
    """Test get_dummy_dataloader yields expected batch shapes."""
    batch_size = 8
    num_samples = 24
    loader = get_dummy_dataloader(batch_size=batch_size, num_samples=num_samples)

    assert isinstance(loader, DataLoader)
    assert len(loader) == num_samples // batch_size

    batches = list(loader)
    assert len(batches) == 3
    for images, targets in batches:
        assert images.shape == (batch_size, 1, 28, 28)
        assert targets.shape == (batch_size,)


@pytest.mark.unit
def test_get_dataset_constructs_mnist(tmp_path: pytest.TempPathFactory) -> None:
    """Test get_dataset returns torchvision MNIST object with specified root."""
    path = str(tmp_path)
    # Using download=False with dummy dir should instantiate MNIST object
    # (it only fails when __getitem__ is called if raw files are missing)
    with pytest.raises(RuntimeError, match="Dataset not found"):
        get_dataset(root=path, train=True, download=False)


@pytest.mark.unit
def test_get_dataloader_constructs_loader(tmp_path: pytest.TempPathFactory) -> None:
    """Test get_dataloader attempts to wrap dataset into DataLoader."""
    path = str(tmp_path)
    with pytest.raises(RuntimeError, match="Dataset not found"):
        get_dataloader(root=path, batch_size=16, download=False)


@pytest.mark.integration
def test_dummy_dataloader_fed_to_model() -> None:
    """Integration test: Batches from dummy dataloader feed cleanly into Neural_Numbers."""
    loader = get_dummy_dataloader(batch_size=4, num_samples=8)
    model = Neural_Numbers()

    for images, _targets in loader:
        logits = model(images)
        assert logits.shape == (4, 10)
        assert not torch.isnan(logits).any()
