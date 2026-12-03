import argparse
from pathlib import Path
from typing import Any, cast

import mlflow
import onnx
import torch
import torch.nn as nn
from loguru import logger

from mlops.models import Neural_Numbers, load_model, setup_mlflow
from mlops.train import build_model_from_params, load_params


def load_pytorch_checkpoint(
    weights_path: str | Path,
    model_cfg: dict[str, Any] | None = None,
) -> tuple[Neural_Numbers, int]:
    """Load a Neural_Numbers checkpoint, inferring layer sizes from state_dict shapes."""
    pt_path = Path(weights_path)
    if not pt_path.exists():
        raise FileNotFoundError(
            f"PyTorch weights not found at {pt_path}. Run training first."
        )

    state_dict = torch.load(pt_path, weights_only=True)
    required_keys = (
        "conv1.conv.weight",
        "conv2.conv.weight",
        "block.linear.weight",
        "classifier.weight",
    )
    if all(key in state_dict for key in required_keys):
        in_channels = int(state_dict["conv1.conv.weight"].shape[1])
        c1 = int(state_dict["conv1.conv.weight"].shape[0])
        c2 = int(state_dict["conv2.conv.weight"].shape[0])
        hidden_dim = int(state_dict["block.linear.weight"].shape[0])
        num_classes = int(state_dict["classifier.weight"].shape[0])
        model = Neural_Numbers(
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            conv_channels=(c1, c2),
        )
        model.load_state_dict(state_dict)
        return model, in_channels

    cfg = model_cfg or {}
    model = build_model_from_params(cfg)
    load_model(model, pt_path)
    return model, int(cfg.get("in_channels", 1))


def export_to_onnx(
    model: nn.Module,
    onnx_path: str | Path = "models/model.onnx",
    in_channels: int = 1,
) -> Path:
    """Export a PyTorch model to ONNX format and validate the resulting graph."""
    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    sample_input = torch.randn(1, in_channels, 28, 28)
    batch_dim = torch.export.Dim("batch", min=1, max=1024)

    torch.onnx.export(
        model,
        (sample_input,),
        str(out_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_shapes=({0: batch_dim},),
        external_data=False,
    )

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)
    logger.info(f"ONNX model exported and verified at {out_path}")
    return out_path


def convert_saved_model_to_onnx(
    params_path: str | Path = "params.yaml",
    weights_path: str | Path | None = None,
    onnx_path: str | Path | None = None,
    model_uri: str | None = None,
) -> Path:
    """Load trained PyTorch weights (or MLflow Registry model) and export to ONNX."""
    params = load_params(params_path) if Path(params_path).exists() else {}
    model_cfg = dict(params.get("model", {}))
    train_cfg = dict(params.get("train", {}))
    mlflow_cfg = dict(params.get("mlflow", {}))

    save_dir = Path(str(train_cfg.get("save_dir", "models")))
    out_path = (
        Path(onnx_path) if onnx_path is not None else save_dir / "model.onnx"
    )
    in_channels = int(model_cfg.get("in_channels", 1))

    if model_uri is not None:
        experiment_name = str(mlflow_cfg.get("experiment_name", "mnist-dvc"))
        setup_mlflow(experiment_name=experiment_name)
        logger.info(f"Loading PyTorch model from MLflow URI: {model_uri}")
        model = cast(nn.Module, mlflow.pytorch.load_model(model_uri))
    else:
        pt_path = (
            Path(weights_path)
            if weights_path is not None
            else save_dir / "best_model.pt"
        )
        model, in_channels = load_pytorch_checkpoint(pt_path, model_cfg)
        logger.info(f"Loaded PyTorch weights from {pt_path}")

    return export_to_onnx(model=model, onnx_path=out_path, in_channels=in_channels)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export trained model to ONNX.")
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    parser.add_argument(
        "--weights",
        default=None,
        help="Path to PyTorch state_dict (.pt). Defaults to <save_dir>/best_model.pt",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output ONNX path. Defaults to <save_dir>/model.onnx",
    )
    parser.add_argument(
        "--model-uri",
        default=None,
        help="Optional MLflow model URI (e.g. models:/mnist-cnn@champion)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    convert_saved_model_to_onnx(
        params_path=args.params,
        weights_path=args.weights,
        onnx_path=args.output,
        model_uri=args.model_uri,
    )
