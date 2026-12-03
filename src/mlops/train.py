import json
import os
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch
import yaml
from loguru import logger
from mlflow.models import infer_signature
from torch.utils.data import DataLoader, Subset

from mlops.dataloader import get_dataset, get_dummy_dataloader
from mlops.models import Neural_Numbers, load_model, setup_mlflow, train_and_evaluate


def load_params(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Load pipeline parameters from a YAML file."""
    with Path(params_path).open("r", encoding="utf-8") as file:
        loaded = yaml.safe_load(file)
    if not isinstance(loaded, dict):
        raise ValueError(
            f"Expected mapping in {params_path}, got {type(loaded).__name__}"
        )
    return loaded


def build_dataloaders(data_cfg: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    """Create training and validation DataLoaders from MNIST or synthetic fallback."""
    root = str(data_cfg.get("root", "data"))
    batch_size = int(data_cfg.get("batch_size", 64))
    val_batch_size = int(data_cfg.get("val_batch_size", 128))
    train_subset_size = int(data_cfg.get("train_subset_size", 6000))
    val_subset_size = int(data_cfg.get("val_subset_size", 1000))

    try:
        ds_train = get_dataset(root=root, train=True, download=False)
        ds_val = get_dataset(root=root, train=False, download=False)
        train_sub = Subset(ds_train, range(min(train_subset_size, len(ds_train))))
        val_sub = Subset(ds_val, range(min(val_subset_size, len(ds_val))))
        train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_sub, batch_size=val_batch_size)
        logger.info(
            f"Loaded MNIST dataset: {len(train_sub)} train samples, {len(val_sub)} val samples."
        )
    except Exception as exc:
        logger.warning(
            f"Local MNIST dataset not available ({exc}). Using synthetic dummy data."
        )
        train_loader = get_dummy_dataloader(
            batch_size=min(batch_size, 16), num_samples=64, shuffle=True
        )
        val_loader = get_dummy_dataloader(
            batch_size=min(val_batch_size, 16), num_samples=32, shuffle=False
        )

    return train_loader, val_loader


def build_model_from_params(model_cfg: dict[str, Any]) -> Neural_Numbers:
    """Instantiate Neural_Numbers using parameters from params.yaml."""
    return Neural_Numbers(
        in_channels=int(model_cfg.get("in_channels", 1)),
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        num_classes=int(model_cfg.get("num_classes", 10)),
        conv_channels=(
            int(model_cfg.get("conv1_channels", 16)),
            int(model_cfg.get("conv2_channels", 32)),
        ),
    )


def _flatten_params(params: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested parameter sections for MLflow parameter logging."""
    flat: dict[str, Any] = {}
    for section, values in params.items():
        if isinstance(values, dict):
            for key, value in values.items():
                flat[f"{section}.{key}"] = value
        else:
            flat[section] = values
    return flat


def run_training_pipeline(params_path: str | Path = "params.yaml") -> dict[str, float]:
    """Execute DVC-parameterized model training and log parameters, metrics, and artifacts to MLflow."""
    params = load_params(params_path)
    data_cfg = params.get("data", {})
    model_cfg = params.get("model", {})
    train_cfg = params.get("train", {})
    mlflow_cfg = params.get("mlflow", {})

    experiment_name = str(mlflow_cfg.get("experiment_name", "mnist-dvc"))
    setup_mlflow(experiment_name=experiment_name)

    train_loader, val_loader = build_dataloaders(data_cfg)
    model = build_model_from_params(model_cfg)

    epochs = int(train_cfg.get("epochs", 2))
    lr = float(train_cfg.get("lr", 0.05))
    momentum = float(train_cfg.get("momentum", 0.9))
    save_dir = Path(str(train_cfg.get("save_dir", "models")))
    metrics_path = Path(str(train_cfg.get("metrics_path", "output/metrics.json")))
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    dvc_exp_name = os.environ.get("DVC_EXP_NAME")
    run_name = (
        dvc_exp_name
        or f"dvc_lr={lr}_mom={momentum}_ep={epochs}_h={model_cfg.get('hidden_dim', 128)}"
    )

    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("pipeline", "dvc")
        if dvc_exp_name:
            mlflow.set_tag("dvc.exp_name", dvc_exp_name)

        mlflow.log_params(_flatten_params(params))
        if Path(params_path).exists():
            mlflow.log_artifact(str(params_path))

        trained_model, metrics = train_and_evaluate(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            lr=lr,
            momentum=momentum,
            model=model,
            save_dir=save_dir,
            use_mlflow=True,
        )
        best_weights = save_dir / "best_model.pt"
        if best_weights.exists():
            load_model(trained_model, best_weights)

        registered_name = mlflow_cfg.get("registered_model_name")
        if registered_name:
            in_channels = int(model_cfg.get("in_channels", 1))
            sample_input = np.zeros((1, in_channels, 28, 28), dtype=np.float32)
            trained_model.eval()
            with torch.no_grad():
                sample_output = trained_model(torch.from_numpy(sample_input)).numpy()

            torch_ver = torch.__version__.split("+")[0]
            mlflow.pytorch.log_model(
                trained_model,
                name="model",
                registered_model_name=str(registered_name),
                signature=infer_signature(sample_input, sample_output),
                input_example=sample_input,
                pip_requirements=[
                    f"mlflow=={mlflow.__version__}",
                    f"torch=={torch_ver}",
                ],
            )
        metrics_payload: dict[str, float] = {
            "final_loss": float(metrics["loss"]),
            "final_accuracy": float(metrics["accuracy"]),
        }
        metrics_path.write_text(
            json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8"
        )
        mlflow.log_artifact(str(metrics_path))

    logger.info(
        f"Training pipeline completed: loss={metrics_payload['final_loss']:.4f}, "
        f"accuracy={metrics_payload['final_accuracy']:.4f}"
    )
    return metrics_payload


if __name__ == "__main__":
    run_training_pipeline()
