import os
import socket
from pathlib import Path
from typing import cast
from urllib.parse import urlparse

import mlflow
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from mlops.metrics import accuracy


def setup_mlflow(
    tracking_uri: str | None = None,
    experiment_name: str = "mnist",
) -> None:
    """Configure MLflow tracking URI and experiment.

    Falls back to local SQLite database if remote server is unreachable.
    """
    env_uri = os.environ.get("MLFLOW_TRACKING_URI")
    uri: str = tracking_uri or env_uri or "http://127.0.0.1:5000/"

    if uri.startswith(("http://", "https://")):
        parsed = urlparse(uri)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        server_available = False
        try:
            with socket.create_connection((host, port), timeout=0.5):
                server_available = True
        except OSError:
            server_available = False

        if not server_available:
            fallback_uri = "sqlite:///mlflow.db"
            logger.warning(
                f"MLflow server at {uri} is unreachable. Falling back to local tracking at {fallback_uri}"
            )
            uri = fallback_uri

    mlflow.set_tracking_uri(uri)
    try:
        mlflow.set_experiment(experiment_name)
    except Exception as exc:
        logger.warning(f"Could not set MLflow experiment '{experiment_name}': {exc}")


class ConvBlock(nn.Module):
    """A convolutional block with Conv2d, ReLU, and optional MaxPool2d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
        pool: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=kernel_size, padding=padding
        )
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) if pool else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.relu(x)
        x = self.pool(x)
        return cast(torch.Tensor, x)


class DenseBlock(nn.Module):
    """A dense neural network block consisting of a Linear layer followed by ReLU."""

    def __init__(self, in_features: int = 32 * 7 * 7, out_features: int = 128) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.relu(self.linear(x)))


class Neural_Numbers(nn.Module):
    """Convolutional neural network (CNN) for digit classification."""

    def __init__(
        self,
        in_channels: int = 1,
        hidden_dim: int = 128,
        num_classes: int = 10,
        conv_channels: tuple[int, int] = (16, 32),
        input_dim: int | None = None,
    ) -> None:
        super().__init__()
        c1, c2 = conv_channels
        self.conv1 = ConvBlock(in_channels, c1)
        self.conv2 = ConvBlock(c1, c2)
        self.flatten = nn.Flatten()
        self.block = DenseBlock(in_features=c2 * 7 * 7, out_features=hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.model = nn.Sequential(
            self.conv1,
            self.conv2,
            self.flatten,
            self.block,
            self.classifier,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.view(x.size(0), 1, 28, 28)
        return cast(torch.Tensor, self.model(x))


def save_model(model: nn.Module, path: str | Path) -> Path:
    """Save model state dict to specified path or directory.

    Args:
        model: PyTorch model to save.
        path: Filepath or directory where model weights should be saved.

    Returns:
        Path to saved file.
    """
    save_path = Path(path)
    if save_path.is_dir() or save_path.suffix == "":
        save_path = save_path / "best_model.pt"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    logger.info(f"Model saved to {save_path}")
    return save_path


def load_model(
    model: nn.Module,
    path: str | Path,
) -> nn.Module:
    """Load model state dict from specified path or directory.

    Args:
        model: PyTorch model instance to load weights into.
        path: Filepath or directory containing weights file.

    Returns:
        Model with loaded weights.
    """
    save_path = Path(path)
    if save_path.is_dir() or save_path.suffix == "":
        save_path = save_path / "best_model.pt"
    state_dict = torch.load(save_path, weights_only=True)
    model.load_state_dict(state_dict)
    return model


def train(
    X: DataLoader,
    epochs: int = 4,
    lr: float = 0.001,
    momentum: float = 0.9,
    model: Neural_Numbers | None = None,
    val_loader: DataLoader | None = None,
    save_dir: str | Path | None = None,
    use_mlflow: bool = False,
) -> Neural_Numbers:
    """Train Neural_Numbers model on given DataLoader.

    Args:
        X: DataLoader containing (image, label) batches.
        epochs: Number of training epochs.
        lr: Learning rate for SGD.
        momentum: Momentum for SGD optimizer.
        model: Optional pre-existing Neural_Numbers instance.
        val_loader: Optional DataLoader for validation after each epoch.
        save_dir: Optional directory or file path to save the best model weights.
        use_mlflow: If True, log training metrics and parameters to MLflow.

    Returns:
        Trained Neural_Numbers model.
    """
    if model is None:
        model = Neural_Numbers()

    model.train()
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)

    best_accuracy = -1.0
    best_loss = float("inf")

    created_run = False
    if use_mlflow:
        if not mlflow.active_run():
            mlflow.start_run(run_name=f"lr={lr}_epochs={epochs}_momentum={momentum}")
            created_run = True
        mlflow.log_params({"lr": lr, "epochs": epochs, "momentum": momentum})

    try:
        for epoch in range(epochs):
            logger.info(f"Epoch: {epoch + 1}")
            loss_val = 0.0
            accuracy_val = 0.0
            batch_count = len(X)

            for img, label in (pbar := tqdm(X, desc=f"Epoch {epoch + 1}")):
                optimizer.zero_grad()

                if label.ndim == 1:
                    label_target = F.one_hot(label, 10).float()
                else:
                    label_target = label.float()

                pred = model(img)
                loss = loss_function(pred, label_target)

                loss_item = loss.item()
                loss_val += loss_item

                accuracy_item = accuracy(pred, label_target)
                accuracy_val += accuracy_item
                pbar.set_description(
                    f"loss: {loss_item:.4f} accuracy: {accuracy_item:.3f}"
                )
                loss.backward()
                optimizer.step()

            if batch_count > 0:
                epoch_loss = loss_val / batch_count
                epoch_acc = accuracy_val / batch_count
                logger.info(f"Loss: {epoch_loss:.4f}")
                logger.info(f"Accuracy: {epoch_acc:.3f}")

                if use_mlflow and mlflow.active_run():
                    mlflow.log_metrics(
                        {"train_loss": epoch_loss, "train_accuracy": epoch_acc},
                        step=epoch + 1,
                    )

            if val_loader is not None:
                val_metrics = evaluate(model, val_loader)
                model.train()

                if use_mlflow and mlflow.active_run():
                    mlflow.log_metrics(
                        {
                            "val_loss": val_metrics["loss"],
                            "val_accuracy": val_metrics["accuracy"],
                        },
                        step=epoch + 1,
                    )

                if save_dir is not None:
                    is_better = val_metrics["accuracy"] > best_accuracy or (
                        val_metrics["accuracy"] == best_accuracy
                        and val_metrics["loss"] < best_loss
                    )
                    if is_better:
                        best_accuracy = val_metrics["accuracy"]
                        best_loss = val_metrics["loss"]
                        saved_path = save_model(model, save_dir)
                        if use_mlflow and mlflow.active_run():
                            mlflow.log_artifact(str(saved_path))
            elif save_dir is not None and batch_count > 0:
                avg_train_loss = loss_val / batch_count
                if avg_train_loss < best_loss:
                    best_loss = avg_train_loss
                    saved_path = save_model(model, save_dir)
                    if use_mlflow and mlflow.active_run():
                        mlflow.log_artifact(str(saved_path))
    finally:
        if created_run and mlflow.active_run():
            mlflow.end_run()

    return model


def evaluate(
    model: nn.Module,
    val_loader: DataLoader,
) -> dict[str, float]:
    """Evaluate model on given DataLoader and return run metrics (loss, accuracy).

    Args:
        model: Neural network model to evaluate.
        val_loader: DataLoader containing validation/test batches.

    Returns:
        Dict containing average 'loss' and 'accuracy' over the run.
    """
    model.eval()
    loss_function = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_accuracy = 0.0
    batch_count = len(val_loader)

    if batch_count == 0:
        logger.warning("Empty DataLoader passed to evaluate.")
        return {"loss": 0.0, "accuracy": 0.0}

    with torch.no_grad():
        for img, label in val_loader:
            if label.ndim == 1:
                label_target = F.one_hot(label, 10).float()
            else:
                label_target = label.float()

            pred = model(img)
            loss = loss_function(pred, label_target)

            total_loss += loss.item()
            total_accuracy += accuracy(pred, label_target)

    avg_loss = total_loss / batch_count
    avg_accuracy = total_accuracy / batch_count
    logger.info(f"Run Evaluation - Loss: {avg_loss:.4f}, Accuracy: {avg_accuracy:.3f}")
    return {"loss": avg_loss, "accuracy": avg_accuracy}


def train_and_evaluate(
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 4,
    lr: float = 0.001,
    momentum: float = 0.9,
    model: Neural_Numbers | None = None,
    save_dir: str | Path | None = "models",
    use_mlflow: bool = False,
) -> tuple[Neural_Numbers, dict[str, float]]:
    """Run model training and evaluate metrics on validation DataLoader.

    Args:
        train_loader: DataLoader containing training batches.
        val_loader: DataLoader containing validation/test batches.
        epochs: Number of training epochs.
        lr: Learning rate for SGD optimizer.
        momentum: Momentum for SGD optimizer.
        model: Optional pre-existing Neural_Numbers instance.
        save_dir: Optional directory to save the best model weights.
        use_mlflow: If True, log training and evaluation metrics to MLflow.

    Returns:
        Tuple of (trained_model, metrics_dict).
    """
    created_run = False
    if use_mlflow and not mlflow.active_run():
        mlflow.start_run(run_name=f"run_lr={lr}_epochs={epochs}")
        created_run = True

    try:
        trained_model = train(
            X=train_loader,
            epochs=epochs,
            lr=lr,
            momentum=momentum,
            model=model,
            val_loader=val_loader,
            save_dir=save_dir,
            use_mlflow=use_mlflow,
        )
        metrics = evaluate(model=trained_model, val_loader=val_loader)
        if use_mlflow and mlflow.active_run():
            mlflow.log_metrics(
                {"final_loss": metrics["loss"], "final_accuracy": metrics["accuracy"]}
            )
    finally:
        if created_run and mlflow.active_run():
            mlflow.end_run()

    return trained_model, metrics


def run_multiple_experiments(
    train_loader: DataLoader,
    val_loader: DataLoader,
    param_grid: list[dict[str, float | int]] | None = None,
    save_dir: str | Path | None = "models",
) -> list[dict[str, float | int]]:
    """Run multiple training runs with different hyperparameters and log to MLflow.

    Args:
        train_loader: DataLoader containing training batches.
        val_loader: DataLoader containing validation/test batches.
        param_grid: List of parameter dicts (e.g. lr, momentum, epochs).
        save_dir: Optional directory to save the best model weights.

    Returns:
        List of result dictionaries containing hyperparameters and final metrics.
    """
    if param_grid is None:
        param_grid = [
            {"lr": 0.05, "momentum": 0.9, "epochs": 2},
            {"lr": 0.02, "momentum": 0.9, "epochs": 2},
            {"lr": 0.05, "momentum": 0.95, "epochs": 3},
            {"lr": 0.01, "momentum": 0.85, "epochs": 2},
        ]

    results: list[dict[str, float | int]] = []
    for idx, params in enumerate(param_grid, start=1):
        lr = float(params.get("lr", 0.001))
        momentum = float(params.get("momentum", 0.9))
        epochs = int(params.get("epochs", 2))

        run_name = f"cnn_run_{idx}_lr={lr}_mom={momentum}_ep={epochs}"
        logger.info(f"=== Starting Run {idx}/{len(param_grid)}: {run_name} ===")

        with mlflow.start_run(run_name=run_name):
            trained_model = train(
                X=train_loader,
                epochs=epochs,
                lr=lr,
                momentum=momentum,
                val_loader=val_loader,
                save_dir=save_dir,
                use_mlflow=True,
            )
            metrics = evaluate(model=trained_model, val_loader=val_loader)
            mlflow.log_metrics(
                {"final_loss": metrics["loss"], "final_accuracy": metrics["accuracy"]}
            )
            run_result: dict[str, float | int] = {
                **params,
                "final_loss": metrics["loss"],
                "final_accuracy": metrics["accuracy"],
            }
            results.append(run_result)
            logger.info(
                f"Finished {run_name} -> loss={metrics['loss']:.4f}, accuracy={metrics['accuracy']:.4f}"
            )

    return results


if __name__ == "__main__":
    from mlops.dataloader import get_dataset, get_dummy_dataloader

    setup_mlflow()
    logger.info("Starting multiple training runs with MLflow logging...")
    try:
        ds_train = get_dataset(root="data", train=True, download=False)
        ds_val = get_dataset(root="data", train=False, download=False)
        train_sub = Subset(ds_train, range(min(6000, len(ds_train))))
        val_sub = Subset(ds_val, range(min(1000, len(ds_val))))
        train_loader = DataLoader(train_sub, batch_size=64, shuffle=True)
        val_loader = DataLoader(val_sub, batch_size=128)
        logger.info(
            f"Loaded real MNIST dataset: {len(train_sub)} train samples, {len(val_sub)} val samples."
        )
    except Exception:
        logger.info(
            "Local MNIST dataset not found. Using synthetic dummy data for the runs."
        )
        train_loader = get_dummy_dataloader(batch_size=16, num_samples=64)
        val_loader = get_dummy_dataloader(batch_size=16, num_samples=32)

    save_path = Path("models")
    results = run_multiple_experiments(
        train_loader=train_loader,
        val_loader=val_loader,
        save_dir=save_path,
    )
    logger.info("All experiments finished! Summary:")
    for res in results:
        logger.info(
            f"Run: lr={res['lr']}, momentum={res['momentum']}, epochs={res['epochs']} -> "
            f"loss={res['final_loss']:.4f}, accuracy={res['final_accuracy']:.4f}"
        )
