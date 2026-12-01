from pathlib import Path

import mlflow
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from torch.profiler import ProfilerActivity, profile, record_function, schedule

from mlops.models import setup_mlflow
from mlops.train import build_dataloaders, build_model_from_params, load_params


def run_profiler(
    params_path: str | Path = "params.yaml",
    log_to_mlflow: bool = True,
) -> Path:
    """Profile model training steps with torch.profiler and export a Perfetto-compatible Chrome trace.

    The exported JSON trace can be opened directly in https://ui.perfetto.dev.
    """
    params = load_params(params_path)
    data_cfg = dict(params.get("data", {}))
    model_cfg = dict(params.get("model", {}))
    train_cfg = dict(params.get("train", {}))
    profiler_cfg = dict(params.get("profiler", {}))
    mlflow_cfg = dict(params.get("mlflow", {}))

    if "batch_size" in profiler_cfg:
        data_cfg["batch_size"] = int(profiler_cfg["batch_size"])

    trace_path = Path(
        str(profiler_cfg.get("trace_path", "output/profiler/perfetto_trace.json"))
    )
    summary_path = Path(
        str(profiler_cfg.get("summary_path", "output/profiler/summary.txt"))
    )
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    wait = int(profiler_cfg.get("wait", 1))
    warmup = int(profiler_cfg.get("warmup", 1))
    active = int(profiler_cfg.get("active", 3))
    repeat = int(profiler_cfg.get("repeat", 1))
    total_steps = (wait + warmup + active) * repeat

    train_loader, _ = build_dataloaders(data_cfg)
    model = build_model_from_params(model_cfg)
    model.train()

    lr = float(train_cfg.get("lr", 0.05))
    momentum = float(train_cfg.get("momentum", 0.9))
    num_classes = int(model_cfg.get("num_classes", 10))
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    criterion = nn.CrossEntropyLoss()

    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    prof_schedule = schedule(wait=wait, warmup=warmup, active=active, repeat=repeat)

    data_iter = iter(train_loader)
    with profile(
        activities=activities,
        schedule=prof_schedule,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        for _ in range(total_steps):
            try:
                images, labels = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                images, labels = next(data_iter)

            with record_function("data_prep"):
                optimizer.zero_grad()
                if labels.ndim == 1:
                    targets = F.one_hot(labels, num_classes).float()
                else:
                    targets = labels.float()

            with record_function("forward"):
                preds = model(images)

            with record_function("loss"):
                loss = criterion(preds, targets)

            with record_function("backward"):
                loss.backward()

            with record_function("optimizer_step"):
                optimizer.step()

            prof.step()

    prof.export_chrome_trace(str(trace_path))
    table = prof.key_averages().table(sort_by="cpu_time_total", row_limit=20)
    summary_path.write_text(table + "\n", encoding="utf-8")

    logger.info(f"Perfetto trace exported to {trace_path}")
    logger.info(f"Profiler summary saved to {summary_path}")

    if log_to_mlflow:
        experiment_name = str(mlflow_cfg.get("experiment_name", "mnist-dvc"))
        setup_mlflow(experiment_name=experiment_name)
        with mlflow.start_run(run_name="pytorch-profiler"):
            mlflow.set_tag("pipeline", "dvc")
            mlflow.set_tag("stage", "profile")
            mlflow.log_params(
                {
                    "profiler.wait": wait,
                    "profiler.warmup": warmup,
                    "profiler.active": active,
                    "profiler.repeat": repeat,
                    "profiler.total_steps": total_steps,
                    "profiler.batch_size": data_cfg.get("batch_size", 32),
                }
            )
            mlflow.log_artifact(str(trace_path), artifact_path="profiler")
            mlflow.log_artifact(str(summary_path), artifact_path="profiler")

    return trace_path


if __name__ == "__main__":
    run_profiler()
