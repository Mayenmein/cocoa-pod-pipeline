from __future__ import annotations

import inspect
import json
import os
from functools import wraps
from numbers import Real
from pathlib import Path
from typing import Any, Callable, ParamSpec, TypeVar

import mlflow
import torch

P = ParamSpec("P")
R = TypeVar("R")


def _parameter_value(value: Any) -> str:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return str(value)
    return json.dumps(value, sort_keys=True, default=str)


def tracked_training(
    model_architecture: str,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Create one local MLflow run for each training invocation."""

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        signature = inspect.signature(function)

        @wraps(function)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            mlflow.set_tracking_uri(
                os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
            )
            mlflow.set_experiment(
                os.environ.get("MLFLOW_EXPERIMENT_NAME", "cocoa-pod-classification")
            )
            with mlflow.start_run(run_name=model_architecture):
                mlflow.set_tags(
                    {
                        "model_architecture": model_architecture,
                        "task": "image_classification",
                    }
                )
                mlflow.log_params(
                    {
                        name: _parameter_value(value)
                        for name, value in bound.arguments.items()
                    }
                )
                return function(*args, **kwargs)

        return wrapped

    return decorate


def _flatten_numeric_metrics(
    metrics: dict[str, Any],
    prefix: str = "",
) -> dict[str, float]:
    flattened: dict[str, float] = {}
    for key, value in metrics.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(_flatten_numeric_metrics(value, name))
        elif isinstance(value, torch.Tensor) and value.numel() == 1:
            flattened[name] = float(value.item())
        elif isinstance(value, Real) and not isinstance(value, bool):
            flattened[name] = float(value)
    return flattened


def _metrics_for_artifact(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {
            key: _metrics_for_artifact(item)
            for key, item in value.items()
            if key not in {"y_true", "y_pred", "confusion_matrix_tensor"}
        }
    if isinstance(value, (list, tuple)):
        return [_metrics_for_artifact(item) for item in value]
    if isinstance(value, Real):
        return value.item() if hasattr(value, "item") else value
    return value


def log_epoch_metrics(
    epoch: int,
    train_loss: float,
    validation_metrics: dict[str, Any],
    learning_rate: float,
) -> None:
    metrics = {
        "train.loss": float(train_loss),
        "learning_rate": float(learning_rate),
        **_flatten_numeric_metrics(validation_metrics, "val"),
    }
    mlflow.log_metrics(metrics, step=epoch)
    mlflow.log_dict(
        {
            "train_loss": float(train_loss),
            "learning_rate": float(learning_rate),
            "validation": _metrics_for_artifact(validation_metrics),
        },
        f"metrics/validation_epoch_{epoch:03d}.json",
    )


def log_selected_model(
    checkpoint_path: Path,
    epoch: int,
    validation_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    class_to_idx: dict[str, int],
) -> None:
    mlflow.log_artifact(str(checkpoint_path), artifact_path="models")
    mlflow.log_dict(class_to_idx, "metadata/class_to_idx.json")
    mlflow.set_tag("selected_epoch", str(epoch))
    mlflow.log_metrics(
        {
            **_flatten_numeric_metrics(validation_metrics, "selection.val"),
            **_flatten_numeric_metrics(test_metrics, "test"),
        },
        step=epoch,
    )
    mlflow.log_dict(
        _metrics_for_artifact(test_metrics),
        "metrics/test.json",
    )
