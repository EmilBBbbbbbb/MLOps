from pathlib import Path

import numpy as np
import onnx
import pytest
import yaml

from mlops.model2onnx import convert_saved_model_to_onnx, export_to_onnx
from mlops.models import Neural_Numbers, save_model
from mlops.predict import load_onnx_session, predict_onnx, verify_onnx_model


@pytest.mark.unit
def test_export_to_onnx_creates_valid_model(tmp_path: Path) -> None:
    """Unit test: export_to_onnx writes a valid ONNX graph to the target path."""
    model = Neural_Numbers(in_channels=1, hidden_dim=16, num_classes=10)
    onnx_file = tmp_path / "models" / "model.onnx"

    exported = export_to_onnx(model, onnx_path=onnx_file, in_channels=1)
    assert exported == onnx_file
    assert onnx_file.exists()

    loaded = onnx.load(str(onnx_file))
    onnx.checker.check_model(loaded)


@pytest.mark.integration
def test_convert_and_predict_onnx_end_to_end(tmp_path: Path) -> None:
    """Integration test: convert saved .pt weights to ONNX and verify inference & parity."""
    models_dir = tmp_path / "models"
    params_file = tmp_path / "params.yaml"

    model = Neural_Numbers(
        in_channels=1,
        hidden_dim=16,
        num_classes=10,
        conv_channels=(4, 8),
    )
    weights_file = save_model(model, models_dir)

    params = {
        "data": {
            "root": str(tmp_path / "missing_data"),
            "batch_size": 8,
            "val_batch_size": 8,
        },
        "model": {
            "in_channels": 1,
            "conv1_channels": 4,
            "conv2_channels": 8,
            "hidden_dim": 16,
            "num_classes": 10,
        },
        "train": {
            "save_dir": str(models_dir),
        },
    }
    params_file.write_text(yaml.safe_dump(params), encoding="utf-8")

    onnx_file = convert_saved_model_to_onnx(params_path=params_file)
    assert onnx_file == models_dir / "model.onnx"
    assert onnx_file.exists()

    session = load_onnx_session(onnx_file)
    sample = np.zeros((3, 1, 28, 28), dtype=np.float32)
    preds = predict_onnx(session, sample)
    assert preds.shape == (3, 10)

    report = verify_onnx_model(
        onnx_path=onnx_file,
        params_path=params_file,
        weights_path=weights_file,
    )
    assert report["parity_ok"] is True
    assert float(report["max_diff"]) < 1e-4
