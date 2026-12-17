from __future__ import annotations

import csv
import json
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from typing import Any

from airflow.decorators import dag, task

logger = logging.getLogger(__name__)

DEFAULT_INPUT_PATH = "/opt/airflow/data/input.csv"
DEFAULT_OUTPUT_DIR = "/opt/airflow/output/airflow"
NUMERIC_COLUMNS = ("Age", "Fare")


def extract_csv(input_path: Path, staging_dir: Path) -> Path:
    """Read raw CSV and stage an unmodified copy for downstream tasks."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    staging_dir.mkdir(parents=True, exist_ok=True)
    staged_path = staging_dir / "raw.csv"
    shutil.copyfile(input_path, staged_path)

    with staged_path.open(encoding="utf-8", newline="") as f:
        row_count = sum(1 for _ in csv.DictReader(f))

    logger.info("Extracted %d rows from %s", row_count, input_path)
    return staged_path


def transform_csv(raw_path: Path, staging_dir: Path) -> dict[str, Any]:
    """Deduplicate rows, impute missing values, and compute summary stats."""
    with raw_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    rows_before = len(rows)

    # Remove exact duplicate rows while preserving order.
    seen: set[tuple[str, ...]] = set()
    unique_rows: list[dict[str, str]] = []
    for row in rows:
        key = tuple(row.get(col, "") for col in fieldnames)
        if key not in seen:
            seen.add(key)
            unique_rows.append(row)

    # Compute medians for numeric columns.
    medians: dict[str, float] = {}
    for col in NUMERIC_COLUMNS:
        if col in fieldnames:
            values = [float(r[col]) for r in unique_rows if r.get(col, "").strip() != ""]
            medians[col] = median(values) if values else 0.0

    # Fill missing values.
    cleaned_rows: list[dict[str, str]] = []
    for row in unique_rows:
        cleaned: dict[str, str] = {}
        for col in fieldnames:
            value = row.get(col, "").strip()
            if value == "":
                if col in medians:
                    cleaned[col] = f"{medians[col]:.2f}"
                else:
                    cleaned[col] = "unknown"
            else:
                cleaned[col] = value
        cleaned_rows.append(cleaned)

    staging_dir.mkdir(parents=True, exist_ok=True)
    clean_path = staging_dir / "clean.csv"
    with clean_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cleaned_rows)

    survived_count = sum(1 for r in cleaned_rows if r.get("Survived") == "1")
    rows_after = len(cleaned_rows)
    ages = [float(r["Age"]) for r in cleaned_rows if "Age" in r]
    fares = [float(r["Fare"]) for r in cleaned_rows if "Fare" in r]

    summary = {
        "rows_before": rows_before,
        "rows_after": rows_after,
        "duplicates_removed": rows_before - rows_after,
        "survived_count": survived_count,
        "survival_rate": round(survived_count / rows_after, 4) if rows_after else 0.0,
        "avg_age": round(mean(ages), 2) if ages else 0.0,
        "avg_fare": round(mean(fares), 2) if fares else 0.0,
    }
    logger.info("Transformed dataset: %s", summary)
    return {"clean_path": str(clean_path), "summary": summary}


def load_results(
    clean_path: Path,
    summary: dict[str, Any],
    output_dir: Path,
) -> dict[str, str]:
    """Save final cleaned CSV and JSON summary to the target output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)

    final_csv = output_dir / "titanic_clean.csv"
    summary_json = output_dir / "summary.json"

    shutil.copyfile(clean_path, final_csv)
    summary_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    logger.info("Loaded cleaned CSV to %s and summary to %s", final_csv, summary_json)
    return {"csv_path": str(final_csv), "summary_path": str(summary_json)}


@dag(
    dag_id="simple_titanic_etl",
    description="Very simple Extract-Transform-Load pipeline for Titanic CSV",
    start_date=datetime(2025, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["etl", "mlops"],
)
def simple_titanic_etl() -> None:
    input_path = Path(os.environ.get("ETL_INPUT_PATH", DEFAULT_INPUT_PATH))
    output_dir = Path(os.environ.get("ETL_OUTPUT_DIR", DEFAULT_OUTPUT_DIR))
    staging_dir = output_dir / "staging"

    @task
    def extract() -> str:
        return str(extract_csv(input_path=input_path, staging_dir=staging_dir))

    @task
    def transform(raw_path: str) -> dict[str, Any]:
        return transform_csv(raw_path=Path(raw_path), staging_dir=staging_dir)

    @task
    def load(transformed: dict[str, Any]) -> dict[str, str]:
        return load_results(
            clean_path=Path(transformed["clean_path"]),
            summary=transformed["summary"],
            output_dir=output_dir,
        )

    raw_file = extract()
    transformed_data = transform(raw_file)
    load(transformed_data)


simple_titanic_etl()
