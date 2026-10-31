import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from mlops.dataloader import get_dummy_dataloader
from mlops.metrics import accuracy
from mlops.models import Neural_Numbers, train


@pytest.mark.smoke
def test_train_smoke_dry_run() -> None:
    """Smoke test: Quick dry-run of training loop for 1 epoch on dummy data completes without error."""
    loader = get_dummy_dataloader(batch_size=4, num_samples=8)
    model = train(loader, epochs=1)
    assert isinstance(model, Neural_Numbers)


@pytest.mark.smoke
def test_train_empty_dataloader_smoke() -> None:
    """Smoke test: Running train with an empty dataloader does not crash."""
    empty_dataset = TensorDataset(
        torch.empty((0, 1, 28, 28)), torch.empty((0,), dtype=torch.long)
    )
    empty_loader = DataLoader(empty_dataset, batch_size=4)
    model = train(empty_loader, epochs=1)
    assert isinstance(model, Neural_Numbers)


@pytest.mark.smoke
def test_train_zero_epochs_smoke() -> None:
    """Smoke test: Running train with epochs=0 returns model without modification."""
    loader = get_dummy_dataloader(batch_size=4, num_samples=8)
    model = Neural_Numbers()
    params_before = [p.clone() for p in model.parameters()]
    trained_model = train(loader, epochs=0, model=model)

    assert trained_model is model
    for p_before, p_after in zip(
        params_before, trained_model.parameters(), strict=False
    ):
        assert torch.equal(p_before, p_after)


@pytest.mark.integration
def test_train_updates_parameters() -> None:
    """Integration test: Verify that parameters change after one training epoch."""
    torch.manual_seed(42)
    loader = get_dummy_dataloader(batch_size=4, num_samples=8)
    model = Neural_Numbers()

    initial_params = [p.clone().detach() for p in model.parameters()]

    train(loader, epochs=1, lr=0.05, model=model)

    # At least some parameters must have changed
    parameters_changed = any(
        not torch.equal(p_init, p_curr)
        for p_init, p_curr in zip(initial_params, model.parameters(), strict=False)
    )
    assert parameters_changed, "Model parameters were not updated during training"


@pytest.mark.integration
def test_train_with_one_hot_targets() -> None:
    """Integration test: train() handles dataloaders yielding one-hot targets directly."""
    images = torch.randn(8, 1, 28, 28)
    targets = torch.eye(10)[:8]  # (8, 10) one-hot float targets
    loader = DataLoader(TensorDataset(images, targets), batch_size=4)

    model = train(loader, epochs=1)
    assert isinstance(model, Neural_Numbers)


@pytest.mark.e2e
def test_full_pipeline_e2e() -> None:
    """End-to-End test: Complete pipeline from data loading -> training -> validation -> metrics."""
    train_loader = get_dummy_dataloader(batch_size=4, num_samples=16)
    val_loader = get_dummy_dataloader(batch_size=4, num_samples=8)

    model = Neural_Numbers()

    # Step 1: Train the model
    trained_model = train(train_loader, epochs=2, lr=0.01, model=model)
    assert trained_model is model

    # Step 2: Evaluate on validation set
    trained_model.eval()
    val_losses = []
    val_accuracies = []
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for images, targets in val_loader:
            preds = trained_model(images)
            loss = criterion(preds, targets)
            val_losses.append(loss.item())

            acc = accuracy(preds, targets)
            val_accuracies.append(acc)

    avg_loss = sum(val_losses) / len(val_losses)
    avg_acc = sum(val_accuracies) / len(val_accuracies)

    assert not torch.isnan(torch.tensor(avg_loss))
    assert 0.0 <= avg_acc <= 1.0


@pytest.mark.e2e
def test_train_loss_decreases_e2e() -> None:
    """End-to-End test: Verify model can overfit and reduce loss on a small toy dataset."""
    torch.manual_seed(42)
    # 4 distinct samples with known targets
    images = torch.randn(4, 1, 28, 28)
    targets = torch.tensor([0, 1, 2, 3])
    dataset = TensorDataset(images, targets)
    loader = DataLoader(dataset, batch_size=4)

    model = Neural_Numbers()
    criterion = nn.CrossEntropyLoss()

    # Initial loss
    with torch.no_grad():
        initial_pred = model(images)
        initial_loss = criterion(initial_pred, targets).item()

    # Train for 20 epochs with high learning rate to overfit toy data
    train(loader, epochs=20, lr=0.1, model=model)

    # Final loss
    with torch.no_grad():
        final_pred = model(images)
        final_loss = criterion(final_pred, targets).item()

    assert final_loss < initial_loss, (
        f"Loss did not decrease: initial {initial_loss}, final {final_loss}"
    )
