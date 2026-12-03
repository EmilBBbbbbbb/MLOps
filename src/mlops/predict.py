import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from loguru import logger

from mlops.model2onnx import load_pytorch_checkpoint
from mlops.train import build_dataloaders, load_params


def load_onnx_session(
    onnx_path: str | Path = "models/model.onnx",
) -> ort.InferenceSession:
    """Load an ONNX model into an ONNX Runtime CPU inference session."""
    model_path = Path(onnx_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"ONNX model not found at {model_path}. Run `python -m mlops.model2onnx` first."
        )
    session = ort.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )
    logger.info(f"Loaded ONNX model from {model_path}")
    return session


def predict_onnx(session: ort.InferenceSession, inputs: np.ndarray) -> np.ndarray:
    """Run forward inference with ONNX Runtime and return logits as float32 ndarray."""
    input_name = session.get_inputs()[0].name
    array = np.ascontiguousarray(inputs, dtype=np.float32)
    outputs = session.run(None, {input_name: array})[0]
    return np.asarray(outputs, dtype=np.float32)


def verify_onnx_model(
    onnx_path: str | Path = "models/model.onnx",
    params_path: str | Path = "params.yaml",
    weights_path: str | Path | None = None,
) -> dict[str, float | bool]:
    """Load and test the exported ONNX model (shapes, PyTorch parity, and evaluation)."""
    params = load_params(params_path) if Path(params_path).exists() else {}
    data_cfg = dict(params.get("data", {}))
    model_cfg = dict(params.get("model", {}))
    train_cfg = dict(params.get("train", {}))

    in_channels = int(model_cfg.get("in_channels", 1))
    num_classes = int(model_cfg.get("num_classes", 10))
    save_dir = Path(str(train_cfg.get("save_dir", "models")))
    resolved_onnx = (
        Path(onnx_path)
        if onnx_path != "models/model.onnx"
        else save_dir / "model.onnx"
    )
    resolved_weights = (
        Path(weights_path)
        if weights_path is not None
        else save_dir / "best_model.pt"
    )

    session = load_onnx_session(resolved_onnx)

    input_shape = session.get_inputs()[0].shape
    output_shape = session.get_outputs()[0].shape
    if len(input_shape) >= 2 and isinstance(input_shape[1], int):
        in_channels = input_shape[1]
    if len(output_shape) >= 2 and isinstance(output_shape[1], int):
        num_classes = output_shape[1]

    # 1. Verify dynamic batch axis and output shapes
    rng = np.random.default_rng(42)
    for batch_size in (1, 8):
        sample = rng.standard_normal((batch_size, in_channels, 28, 28)).astype(
            np.float32
        )
        logits = predict_onnx(session, sample)
        if logits.shape != (batch_size, num_classes):
            raise AssertionError(
                f"Expected shape {(batch_size, num_classes)}, got {logits.shape}"
            )
        if not np.isfinite(logits).all():
            raise AssertionError("ONNX output contains NaN or Inf values")
    logger.info("Shape and dynamic batch check passed (batch_size=1 and 8)")

    # 2. Verify numerical parity against PyTorch weights if available
    max_diff = 0.0
    parity_ok = True
    if resolved_weights.exists():
        pt_model, _ = load_pytorch_checkpoint(resolved_weights, model_cfg)
        pt_model.eval()

        test_batch = rng.standard_normal((8, in_channels, 28, 28)).astype(np.float32)
        with torch.no_grad():
            pt_logits = pt_model(torch.from_numpy(test_batch)).numpy()
        ort_logits = predict_onnx(session, test_batch)

        max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
        parity_ok = bool(np.allclose(pt_logits, ort_logits, atol=1e-4))
        if not parity_ok:
            raise AssertionError(
                f"ONNX output diverges from PyTorch: max_diff={max_diff:.6e}"
            )
        logger.info(
            f"PyTorch vs ONNX parity check passed: max_diff={max_diff:.2e}"
        )

    # 3. Evaluate on validation dataset (MNIST or synthetic fallback)
    _, val_loader = build_dataloaders(data_cfg)
    correct = 0
    total = 0
    sample_preds: list[int] = []
    sample_targets: list[int] = []

    for images, labels in val_loader:
        ort_logits = predict_onnx(session, images.numpy())
        preds = np.argmax(ort_logits, axis=1)
        targets = (
            labels.numpy()
            if labels.ndim == 1
            else np.argmax(labels.numpy(), axis=1)
        )
        correct += int(np.sum(preds == targets))
        total += int(targets.shape[0])
        if len(sample_preds) < 5:
            needed = 5 - len(sample_preds)
            sample_preds.extend(int(x) for x in preds[:needed])
            sample_targets.extend(int(x) for x in targets[:needed])

    val_accuracy = correct / total if total > 0 else 0.0
    logger.info(
        f"ONNX validation accuracy: {val_accuracy:.4f} ({correct}/{total}), "
        f"sample preds={sample_preds}, targets={sample_targets}"
    )

    return {
        "val_accuracy": val_accuracy,
        "max_diff": max_diff,
        "parity_ok": parity_ok,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load and test ONNX model inference.")
    parser.add_argument(
        "--onnx",
        default="models/model.onnx",
        help="Path to ONNX model file",
    )
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    parser.add_argument(
        "--weights",
        default=None,
        help="Optional PyTorch weights (.pt) for parity comparison",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    verify_onnx_model(
        onnx_path=args.onnx,
        params_path=args.params,
        weights_path=args.weights,
    )
