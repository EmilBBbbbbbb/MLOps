from __future__ import annotations

import csv
import importlib.util
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

DAG_FILE = Path(__file__).resolve().parents[1] / "airflow" / "dags" / "simple_etl.py"


def _load_dag_module() -> ModuleType:
    """Import the Airflow DAG module without requiring apache-airflow in .venv."""
    if "airflow" not in sys.modules:
        airflow_mod = ModuleType("airflow")
        decorators_mod = ModuleType("airflow.decorators")

        def _fake_dag(*_args: Any, **_kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
                def _wrapper(*_w_args: Any, **_w_kwargs: Any) -> None:
                    return None

                return _wrapper

            return _decorator

        def _fake_task(fn: Callable[..., Any] | None = None, **_kwargs: Any) -> Any:
            if fn is not None:
                return fn
            return lambda inner: inner

        decorators_mod.dag = _fake_dag  # type: ignore[attr-defined]
        decorators_mod.task = _fake_task  # type: ignore[attr-defined]
        airflow_mod.decorators = decorators_mod  # type: ignore[attr-defined]
        sys.modules["airflow"] = airflow_mod
        sys.modules["airflow.decorators"] = decorators_mod

    spec = importlib.util.spec_from_file_location("simple_etl_dag", DAG_FILE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_etl_pipeline_deduplicates_and_imputes(tmp_path: Path) -> None:
    etl = _load_dag_module()

    input_csv = tmp_path / "input.csv"
    input_csv.write_text(
        "\n".join(
            [
                "PassengerId,Survived,Pclass,Name,Sex,Age,Fare,Cabin,Embarked",
                '1,0,3,"Alice",female,20,10.0,,S',
                '1,0,3,"Alice",female,20,10.0,,S',
                '2,1,1,"Bob",male,40,30.0,C85,C',
                '3,1,2,"Charlie",male,,,B10,',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    output_dir = tmp_path / "out"
    staging_dir = output_dir / "staging"

    raw_path = etl.extract_csv(input_path=input_csv, staging_dir=staging_dir)
    transformed = etl.transform_csv(raw_path=raw_path, staging_dir=staging_dir)
    loaded = etl.load_results(
        clean_path=Path(transformed["clean_path"]),
        summary=transformed["summary"],
        output_dir=output_dir,
    )

    final_csv = Path(loaded["csv_path"])
    summary_json = Path(loaded["summary_path"])
    assert final_csv.exists()
    assert summary_json.exists()

    with final_csv.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 3
    assert rows[0]["Cabin"] == "unknown"
    assert rows[2]["Age"] == "30.00"
    assert rows[2]["Fare"] == "20.00"
    assert rows[2]["Embarked"] == "unknown"

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary["rows_before"] == 4
    assert summary["rows_after"] == 3
    assert summary["duplicates_removed"] == 1
    assert summary["survived_count"] == 2
    assert summary["survival_rate"] == round(2 / 3, 4)


@pytest.mark.unit
def test_extract_missing_file_raises(tmp_path: Path) -> None:
    etl = _load_dag_module()

    with pytest.raises(FileNotFoundError):
        etl.extract_csv(
            input_path=tmp_path / "does_not_exist.csv",
            staging_dir=tmp_path / "staging",
        )
