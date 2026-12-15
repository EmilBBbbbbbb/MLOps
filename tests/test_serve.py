import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from mlops.model2onnx import export_to_onnx
from mlops.models import Neural_Numbers
from mlops.predict import load_onnx_session, predict_onnx
from mlops.serve import create_app


@pytest.fixture
def exported_onnx_path(tmp_path: Path) -> Path:
    """Create and export a small Neural_Numbers model to ONNX for serve tests."""
    model = Neural_Numbers(
        in_channels=1,
        hidden_dim=16,
        num_classes=10,
        conv_channels=(4, 8),
    )
    onnx_path = tmp_path / "model.onnx"
    return export_to_onnx(model, onnx_path=onnx_path, in_channels=1)


@pytest.mark.unit
def test_health_returns_503_when_model_missing(tmp_path: Path) -> None:
    """Health endpoint reports 503 when the ONNX model file does not exist."""
    app = create_app(model_path=tmp_path / "missing.onnx")
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 503
    payload = response.json()
    assert payload["status"] == "unavailable"
    assert payload["model_loaded"] is False


@pytest.mark.integration
def test_predict_json_shapes_and_parity(exported_onnx_path: Path) -> None:
    """JSON /predict handles 2D, flat, and 4D inputs and matches direct ONNX output."""
    app = create_app(model_path=exported_onnx_path)
    rng = np.random.default_rng(123)
    sample_2d = rng.random((28, 28), dtype=np.float32)
    sample_batch = rng.random((3, 1, 28, 28), dtype=np.float32)

    session = load_onnx_session(exported_onnx_path)
    expected_logits = predict_onnx(session, sample_batch)

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["model_loaded"] is True

        resp_2d = client.post("/predict", json={"inputs": sample_2d.tolist()})
        assert resp_2d.status_code == 200
        data_2d = resp_2d.json()
        assert len(data_2d["predictions"]) == 1
        assert len(data_2d["probabilities"][0]) == 10
        assert np.isclose(sum(data_2d["probabilities"][0]), 1.0, atol=1e-5)

        resp_flat = client.post(
            "/predict", json={"inputs": sample_2d.reshape(784).tolist()}
        )
        assert resp_flat.status_code == 200
        assert resp_flat.json()["predictions"] == data_2d["predictions"]

        resp_batch = client.post(
            "/predict", json={"inputs": sample_batch.tolist()}
        )
        assert resp_batch.status_code == 200
        data_batch = resp_batch.json()
        assert len(data_batch["predictions"]) == 3
        assert np.allclose(
            np.asarray(data_batch["logits"], dtype=np.float32),
            expected_logits,
            atol=1e-5,
        )


@pytest.mark.unit
def test_predict_json_rejects_invalid_shape(exported_onnx_path: Path) -> None:
    """JSON /predict returns 422 for unsupported tensor shapes."""
    app = create_app(model_path=exported_onnx_path)
    with TestClient(app) as client:
        response = client.post("/predict", json={"inputs": [[1.0, 2.0, 3.0]]})
    assert response.status_code == 422


@pytest.mark.integration
def test_predict_image_upload_and_invalid_image(exported_onnx_path: Path) -> None:
    """Multipart /predict/image accepts PNG images and rejects invalid payloads."""
    app = create_app(model_path=exported_onnx_path)
    img = Image.new("L", (64, 64), color=128)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    with TestClient(app) as client:
        resp_ok = client.post(
            "/predict/image",
            files={"file": ("digit.png", buf.getvalue(), "image/png")},
        )
        assert resp_ok.status_code == 200
        data = resp_ok.json()
        assert len(data["predictions"]) == 1
        assert 0 <= data["predictions"][0] <= 9
        assert np.isclose(sum(data["probabilities"][0]), 1.0, atol=1e-5)

        resp_bad = client.post(
            "/predict/image",
            files={"file": ("bad.png", b"not-an-image", "image/png")},
        )
        assert resp_bad.status_code == 400


@pytest.mark.unit
def test_predict_requires_api_key_when_configured(exported_onnx_path: Path) -> None:
    """When API_KEY is set, /predict enforces the X-API-Key header while /health stays open."""
    app = create_app(model_path=exported_onnx_path, api_key="test-secret")
    sample = np.zeros((28, 28), dtype=np.float32).tolist()

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["auth_enabled"] is True

        resp_no_key = client.post("/predict", json={"inputs": sample})
        assert resp_no_key.status_code == 401

        resp_wrong_key = client.post(
            "/predict",
            json={"inputs": sample},
            headers={"X-API-Key": "wrong-secret"},
        )
        assert resp_wrong_key.status_code == 401

        resp_ok = client.post(
            "/predict",
            json={"inputs": sample},
            headers={"X-API-Key": "test-secret"},
        )
        assert resp_ok.status_code == 200
