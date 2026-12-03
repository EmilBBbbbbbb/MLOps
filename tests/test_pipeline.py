import json
from pathlib import Path

import pytest
import yaml

from mlops.profiler import run_profiler
from mlops.train import load_params, run_training_pipeline


@pytest.mark.unit
def test_load_params_reads_yaml(tmp_path: Path) -> None:
    """Unit test: load_params parses YAML dictionary cleanly."""
    params_file = tmp_path / "params.yaml"
    params_file.write_text("train:\n  epochs: 3\n  lr: 0.01\n", encoding="utf-8")

    params = load_params(params_file)
    assert params["train"]["epochs"] == 3
    assert params["train"]["lr"] == 0.01


@pytest.mark.integration
def test_run_training_pipeline_with_temp_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Integration test: run_training_pipeline trains, saves metrics JSON, and logs to MLflow."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    metrics_file = tmp_path / "metrics.json"
    models_dir = tmp_path / "models"
    params_file = tmp_path / "params.yaml"

    params = {
        "data": {
            "root": str(tmp_path / "missing_data"),
            "train_subset_size": 16,
            "val_subset_size": 8,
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
            "epochs": 1,
            "lr": 0.01,
            "momentum": 0.9,
            "save_dir": str(models_dir),
            "metrics_path": str(metrics_file),
        },
        "mlflow": {
            "experiment_name": "test-dvc-pipeline",
            "registered_model_name": "test-mnist-cnn",
        },
    }
    monkeypatch.chdir(tmp_path)
    params_file.write_text(yaml.safe_dump(params), encoding="utf-8")

    result = run_training_pipeline(params_file)
    assert "final_loss" in result
    assert "final_accuracy" in result
    assert metrics_file.exists()
    saved_metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert saved_metrics == result
    assert (models_dir / "best_model.pt").exists()

    from mlflow.tracking import MlflowClient

    versions = MlflowClient().search_model_versions("name='test-mnist-cnn'")
    assert len(versions) == 1


@pytest.mark.integration
def test_run_profiler_exports_perfetto_trace(tmp_path: Path) -> None:
    """Integration test: run_profiler exports a valid Perfetto Chrome trace JSON."""
    trace_file = tmp_path / "profiler" / "perfetto_trace.json"
    summary_file = tmp_path / "profiler" / "summary.txt"
    params_file = tmp_path / "params.yaml"

    params = {
        "data": {
            "root": str(tmp_path / "missing_data"),
            "batch_size": 8,
        },
        "model": {
            "in_channels": 1,
            "conv1_channels": 4,
            "conv2_channels": 8,
            "hidden_dim": 16,
            "num_classes": 10,
        },
        "train": {"lr": 0.01, "momentum": 0.9},
        "profiler": {
            "trace_path": str(trace_file),
            "summary_path": str(summary_file),
            "batch_size": 8,
            "wait": 0,
            "warmup": 1,
            "active": 2,
            "repeat": 1,
        },
    }
    params_file.write_text(yaml.safe_dump(params), encoding="utf-8")

    exported = run_profiler(params_path=params_file)
    assert exported == trace_file
    assert trace_file.exists()
    assert summary_file.exists()

    trace_data = json.loads(trace_file.read_text(encoding="utf-8"))
    assert "traceEvents" in trace_data
    event_names = {
        ev.get("name") for ev in trace_data["traceEvents"] if isinstance(ev, dict)
    }
    assert "forward" in event_names
    assert "backward" in event_names
    assert "optimizer_step" in event_names
